"""Single-axis Legendre fast diagonalization with a cached second-band LDL solve."""
from __future__ import annotations

from typing import NamedTuple

import cupy as cp
import numpy as np
from cupy.cuda import cublas

from solver.spectral.assembly import Space
from solver.spectral.mass import TensorMass


class Bands(NamedTuple):
    inverse_pivot: cp.ndarray
    lower: cp.ndarray

_ONE = np.array(1., dtype=np.float64)
_ZERO = np.array(0., dtype=np.float64)
_REORDER = cp.ElementwiseKernel(
    'raw float64 values, int32 n, bool inverse', 'float64 out', r'''
    const int j = i % n, even = (n+1)/2;
    const int src = inverse ? j/2 + (j%2)*even
                            : (j < even ? 2*j : 2*(j-even)+1);
    out = values[i-j+src];
    ''', 'legendre_helmholtz_reorder',
)

_FACTOR = cp.RawKernel(r'''
extern "C" __global__ void legendre_band_factor(
    const double* m, const double* lambda, double* inv, double* l,
    int n, double mass, double viscosity) {
    const int j = threadIdx.x + blockDim.x*blockIdx.x;
    if (j >= n) return;
    const double a = mass + viscosity*lambda[j];
    double last[2] = {0., 0.};
    for (int i=0; i<n; ++i) {
        const int k = i*n+j, p = i&1;
        const double b = a*m[n+i];
        const double g = b*last[p];
        const double d = 1./(a*m[i] + viscosity*m[2*n+i] - b*g);
        l[k] = g;
        inv[k] = d;
        last[p] = d;
    }
}
''', 'legendre_band_factor')

_SOLVE = cp.RawKernel(r'''
extern "C" __global__ void legendre_band_solve(
    double* x, const double* inv, const double* l, int n, bool per_column) {
    const int j = threadIdx.x + blockDim.x*blockIdx.x;
    if (j >= n) return;
    x += blockIdx.y*n*n;
    const int stride = per_column ? n : 1, column = per_column ? j : 0;
    double last[2] = {0., 0.};
    for (int i=0; i<n; ++i) {
        const int k = i*n+j, p = i&1, f = i*stride+column;
        const double a = x[k] - l[f]*last[p];
        last[p] = a;
        x[k] = a*inv[f];
    }
    last[0] = last[1] = 0.;
    for (int i=n-1; i>=0; --i) {
        const int k = i*n+j, p = i&1;
        double a = x[k];
        if (i+2 < n) a -= l[(i+2)*stride+column]*last[p];
        x[k] = a;
        last[p] = a;
    }
}
''', 'legendre_band_solve')


class Helmholtz:
    def __init__(self, x_bands: cp.ndarray, eigenvalues_y: cp.ndarray, qy: tuple[cp.ndarray, ...]) -> None:
        self._x_bands = x_bands
        self._eigenvalues_y = eigenvalues_y
        self._qy = qy
        self._n = eigenvalues_y.size
        self._blocks = (self._n+31)//32

    def factor(self, mass: float, viscosity: float) -> Bands:
        # After transforming only y, each column is independent, with weak
        # matrix (mass+viscosity*lambda_y[j])*M_x + viscosity*K_x.
        n = self._n
        inverse, lower = cp.empty((2, n, n), dtype=cp.float64)
        _FACTOR((self._blocks,), (32,), (self._x_bands, self._eigenvalues_y, inverse, lower,
                                        np.int32(n), np.float64(mass), np.float64(viscosity)))
        return Bands(inverse, lower)

    def _solve(self, values: cp.ndarray, factor: Bands) -> None:
        n = self._n
        _SOLVE((self._blocks, values.size//(n*n)), (32,),
               (values, *factor, np.int32(n), np.bool_(True)))

    def _transform(self, source: cp.ndarray, target: cp.ndarray, handle: int, op: int) -> None:
        rows = source.size//self._n
        src, dst = source.data.ptr, target.data.ptr
        alpha, beta = _ONE.ctypes.data, _ZERO.ctypes.data
        # Row-major buffers are column-major transposes to cuBLAS. A
        # leading dimension of n places both blocks in one band-solve buffer.
        for q in self._qy:
            width = q.shape[0]
            cublas.dgemm(handle, op, cublas.CUBLAS_OP_N, width, rows, width,
                         alpha, q.data.ptr, width, src, self._n, beta, dst, self._n)
            src += width*source.itemsize
            dst += width*target.itemsize

    def _apply_parity(self, load: cp.ndarray, factor: Bands) -> cp.ndarray:
        n = np.int32(self._n)
        packed = _REORDER(cp.ascontiguousarray(load), n, False, size=load.size)
        transformed = cp.empty_like(packed)
        handle = packed.device.cublas_handle
        mode = cublas.getPointerMode(handle)
        host = cublas.CUBLAS_POINTER_MODE_HOST
        # CuPy binds each dgemm to the current stream. Do not read or restore
        # the handle's previous stream: its Python owner may be gone.
        try:
            if mode != host:
                cublas.setPointerMode(handle, host)
            self._transform(packed, transformed, handle, cublas.CUBLAS_OP_T)
            self._solve(transformed, factor)
            self._transform(transformed, packed, handle, cublas.CUBLAS_OP_N)
        finally:
            if mode != host:
                cublas.setPointerMode(handle, mode)
        # Reuse the dead spectral scratch for the natural-order result.
        return _REORDER(packed, n, True, transformed).reshape(load.shape)

    def apply(self, load: cp.ndarray, factor: Bands) -> cp.ndarray:
        if len(self._qy) != 1:
            return self._apply_parity(load, factor)
        qy = self._qy[0]
        transformed = load.reshape(-1, self._n) @ qy
        self._solve(transformed, factor)
        return (transformed @ qy.T).reshape(load.shape)


class MassInverse:
    """Two FP64 band sweeps; the mass factors are identical across columns."""

    def __init__(self, space: Space) -> None:
        self._n = space.size
        factors = TensorMass(space)
        self._x, self._y = (self._ldl(cholesky) for cholesky in (factors.x, factors.y))

    @staticmethod
    def _ldl(cholesky: np.ndarray) -> Bands:
        inverse = 1./cholesky[0]
        lower = np.zeros_like(inverse)
        lower[2:] = cholesky[2, :-2]*inverse[:-2]
        return Bands(cp.asarray(inverse**2), cp.asarray(lower))

    def apply(self, load: cp.ndarray) -> cp.ndarray:
        n = self._n
        blocks = ((n+31)//32, load.size//(n*n))
        x = cp.array(load, copy=True, order='C').reshape(-1, n, n)
        _SOLVE(blocks, (32,), (x, *self._x, np.int32(n), np.bool_(False)))
        y = cp.ascontiguousarray(x.swapaxes(-1, -2))
        _SOLVE(blocks, (32,), (y, *self._y, np.int32(n), np.bool_(False)))
        return cp.ascontiguousarray(y.swapaxes(-1, -2)).reshape(load.shape)
