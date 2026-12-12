"""Resident P2 quadrature for homogeneous Dirichlet velocity on affine triangles."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
from skfem import ElementTriP2, ElementVector

if TYPE_CHECKING:
    from solver.fem.model import FEMModel


_THREADS = 128
_KERNELS = cp.RawModule(code=r'''
// The six P2 functions have two local components each. A negative free
// index denotes a homogeneous wall coefficient.
__device__ inline double value(const double* velocity, int index) {
    return index < 0 ? 0. : velocity[index];
}

extern "C" __global__ void p2_divergence(
    const double* velocity, const int* dofs, const double* inv, const double* basis,
    int ne, int nq, double* out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne*nq) return;
    const int e = i/nq, q = i%nq;
    const double* dr = basis + 6*(nq+q);
    const double* ds = dr + 6*nq;
    double ux = 0., vy = 0.;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const double dx = dr[k]*inv[e] + ds[k]*inv[2*ne+e];
        const double dy = dr[k]*inv[ne+e] + ds[k]*inv[3*ne+e];
        ux += value(velocity, dofs[(2*k)*ne+e])*dx;
        vy += value(velocity, dofs[(2*k+1)*ne+e])*dy;
    }
    out[i] = ux + vy;
}

extern "C" __global__ void p2_convection(
    const double* velocity, const int* dofs, const double* inv, const double* basis,
    int ne, int nq, const double* weights, double* local
) {
    // One thread integrates one triangle. Only the twelve loads leave it.
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    double x[6], y[6], fx[6] = {}, fy[6] = {};
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        x[k] = value(velocity, dofs[(2*k)*ne+e]);
        y[k] = value(velocity, dofs[(2*k+1)*ne+e]);
    }
    for (int q = 0; q < nq; ++q) {
        const double* phi = basis + 6*q;
        const double* dr = phi + 6*nq;
        const double* ds = dr + 6*nq;
        double u = 0., v = 0.;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            u += x[k]*phi[k];
            v += y[k]*phi[k];
        }
        // Pull the advecting velocity back by J^{-1} once per point.
        const double ur = inv[e]*u + inv[ne+e]*v;
        const double us = inv[2*ne+e]*u + inv[3*ne+e]*v;
        double adv[6], ax = 0., ay = 0.;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            adv[k] = ur*dr[k] + us*ds[k];
            ax += x[k]*adv[k];
            ay += y[k]*adv[k];
        }
        const double w = .5*weights[e*nq+q];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            fx[k] += w*(ax*phi[k] - u*adv[k]);
            fy[k] += w*(ay*phi[k] - v*adv[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        local[(2*k)*ne+e] = fx[k];
        local[(2*k+1)*ne+e] = fy[k];
    }
}

extern "C" __global__ void gather_load(
    const double* local, const int* offsets, const int* slots, int count, double* out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double sum = 0.;
    for (int j = offsets[i]; j < offsets[i+1]; ++j) sum += local[slots[j]];
    out[i] = sum;
}
''')


def _blocks(count: int) -> tuple[int]:
    return ((count + _THREADS - 1)//_THREADS,)


class DeviceQuadrature:
    """Use the host's mesh, free ordering and quadrature without retaining the host."""

    def __init__(self, host: FEMModel) -> None:
        basis = host.velocity_basis
        if (not basis.mesh.affine or not isinstance(basis.elem, ElementVector)
                or not isinstance(basis.elem.elem, ElementTriP2) or basis.elem.dim != 2
                or not np.array_equal(host.boundary_dofs, basis.get_dofs().all())
                or np.any(host._boundary_values)):
            raise ValueError('Expected affine P2 triangles with homogeneous no-slip walls')
        ne, nq = basis.dx.shape
        self._size = len(host.free_dofs)
        if max(ne*nq, 12*ne, self._size) > np.iinfo(np.int32).max:
            raise ValueError('P2 quadrature exceeds 32-bit device indexing')

        # ElementVector interleaves components locally. The library map, not
        # arithmetic on global indices, identifies each free coefficient.
        free = np.full(basis.N, -1, dtype=np.int32)
        free[host.free_dofs] = np.arange(self._size, dtype=np.int32)
        dofs = free[basis.element_dofs].ravel()
        # Stable local order per free DOF makes assembly independent of thread order.
        active = np.flatnonzero(dofs >= 0)
        rows = dofs[active]
        offsets = np.zeros(self._size + 1, dtype=np.int32)
        np.cumsum(np.bincount(rows, minlength=self._size), out=offsets[1:])
        self._offsets = cp.asarray(offsets)
        self._slots = cp.asarray(active[np.argsort(rows, kind='stable')], dtype=cp.int32)

        # [value, d/dr, d/ds] x quadrature points x six reference functions.
        reference = np.stack([np.vstack(basis.elem.elem.lbasis(basis.X, k)) for k in range(6)], axis=-1)
        inverse = basis.mapping.invDF(basis.X[:, :1], tind=basis.tind)[..., 0]
        self.weights = cp.asarray(basis.dx, dtype=cp.float64, order='C')
        self._geometry = (cp.asarray(dofs), cp.asarray(inverse, dtype=cp.float64, order='C'),
                          cp.asarray(reference, dtype=cp.float64, order='C'), np.int32(ne), np.int32(nq))
        self._divergence = _KERNELS.get_function('p2_divergence')
        self._convection = _KERNELS.get_function('p2_convection')
        self._gather = _KERNELS.get_function('gather_load')

    def _vector(self, velocity: cp.ndarray) -> cp.ndarray:
        if (not isinstance(velocity, cp.ndarray) or velocity.device.id != self.weights.device.id
                or velocity.dtype != cp.float64 or velocity.shape != (self._size,)):
            raise ValueError('Expected a free P2 FP64 velocity on this CUDA device')
        return cp.ascontiguousarray(velocity)

    def divergence(self, velocity: cp.ndarray) -> cp.ndarray:
        """Physical divergence at all assembly points in [element, point] order."""
        with self.weights.device:
            out = cp.empty_like(self.weights)
            self._divergence(_blocks(out.size), (_THREADS,), (self._vector(velocity), *self._geometry, out))
            return out

    def convection_load(self, velocity: cp.ndarray) -> cp.ndarray:
        """Assemble the skew weak load in free order without applying a mass inverse."""
        with self.weights.device:
            ne = self.weights.shape[0]
            local = cp.empty(12*ne, dtype=cp.float64)
            self._convection(_blocks(ne), (_THREADS,), (self._vector(velocity), *self._geometry, self.weights, local))
            out = cp.empty(self._size, dtype=cp.float64)
            self._gather(_blocks(self._size), (_THREADS,), (local, self._offsets, self._slots, np.int32(self._size), out))
            return out
