"""Device-resident magnetic curl solves in batched Legendre parity blocks."""
from __future__ import annotations

from typing import NamedTuple

import cupy as cp
import numpy as np

from solver.spectral.magnetic import MagneticSolver as HostSolver
from solver.spectral.magnetic import _Axis as HostAxis
from solver.spectral.magnetic import _finite

from ._woodbury_cuda import BatchBLAS, BatchExecution, BoundaryCholesky


class _Axis:
    """Upload the physical Grams and pad the shorter parity with a decoupled mode."""

    def __init__(self, host: HostAxis, parity: np.ndarray, width: int) -> None:
        self.g, self.h = cp.asarray(host.g), cp.asarray(host.h)
        self.s = cp.asarray(np.diag(host.s).copy())
        q = np.zeros((2, width, width))
        trace = np.zeros((2, width))
        eigenvalues = np.ones((2, width))
        for p, modes in enumerate(host.blocks):
            count = len(modes.trace)
            q[p, :count, :count] = modes.q
            trace[p, :count] = modes.trace
            eigenvalues[p, :count] = modes.eigenvalues
        self.trace = cp.asarray(trace[parity])
        self.eigenvalues = cp.asarray(eigenvalues[parity])
        # Strided cuBLAS expects one contiguous basis per (parity pair, RHS).
        self.q = cp.asarray(q[parity, None])
        self.pair = cp.repeat(self.q, 2, axis=1)

    def vectors(self, count: int) -> cp.ndarray:
        if count == 1:
            return self.q
        return self.pair if count == 2 else cp.repeat(self.q, count, axis=1)


class _Factors(NamedTuple):
    inverse: cp.ndarray
    boundary: BoundaryCholesky


class MagneticSolver:
    """Use one device row per load. Only the last exact shift remains cached."""

    def __init__(self, n: int, lx: float, ly: float) -> None:
        host = HostSolver(n, lx, ly)
        self.n = n
        self.width = (n+1)//2
        px, py = np.indices((2, 2)).reshape(2, 4)
        self.x = _Axis(host.x, px, self.width)
        self.y = _Axis(host.y, py, self.width)
        self._sum = self.x.eigenvalues[:, :, None] + self.y.eigenvalues[:, None, :]
        self._mixed = 2*self.x.s[:, None]*self.y.s[None, :]
        self._key: tuple[float, float] | None = None
        self._factors: _Factors | None = None
        self._blas: BatchBLAS | None = None
        self._execution = BatchExecution()
        # Replay reads these scalars at fixed addresses, including after a rejected step.
        self._mass = cp.empty((), dtype=cp.float64)
        self._viscosity = cp.empty((), dtype=cp.float64)
        self.factorizations = 0
        self.solves = 0

    def clear(self) -> None:
        """Release the shift and private cuBLAS workspace. Keep bases and counters."""
        self._execution.close()
        if self._blas is not None:
            self._blas.close()
            self._blas = None
        self._key = None
        self._factors = None

    def _validate(self, vector: cp.ndarray) -> None:
        if (not isinstance(vector, cp.ndarray) or vector.dtype != cp.float64
                or vector.ndim not in (1, 2) or vector.shape[-1] != self.n**2
                or vector.device != self.x.g.device):
            raise ValueError('Expected packed FP64 magnetic fields on the model device')

    def apply_mass(self, vector: cp.ndarray) -> cp.ndarray:
        """Apply the gradient Gram to one packed field or a batch of rows."""
        self._validate(vector)
        a = vector.reshape(-1, self.n, self.n)
        x, y = self.x, self.y
        return ((a @ y.g)*x.s[:, None] + (x.g @ a)*y.s).reshape(vector.shape)

    def apply_stiffness(self, vector: cp.ndarray) -> cp.ndarray:
        """Apply the Laplacian Gram, using diagonal scaling for the mixed term."""
        self._validate(vector)
        a = vector.reshape(-1, self.n, self.n)
        x, y = self.x, self.y
        return (x.h @ a @ y.g + self._mixed*a + x.g @ a @ y.h).reshape(vector.shape)

    def _factor(self, mass: float, viscosity: float) -> _Factors:
        """Factor I + viscosity U.T D^-1 U for all four parity pairs together."""
        d = self._sum
        inverse = 1/(d*(mass + viscosity*d))
        # U = [tx tensor I, I tensor ty]. Only the cross block is dense.
        tx, ty = self.x.trace[:, :, None], self.y.trace[:, None, :]
        scaled = viscosity*inverse
        yy = cp.sum(tx**2*scaled, axis=1)
        xx = cp.sum(ty**2*scaled, axis=2)
        xy = tx*ty*scaled
        w = self.width
        system = cp.zeros((4, 2*w, 2*w), dtype=cp.float64)
        index = cp.arange(2*w)
        system[:, index, index] = 1 + cp.concatenate((yy, xx), axis=1)
        system[:, w:, :w] = xy
        system[:, :w, w:] = xy.swapaxes(1, 2)
        lower = cp.ascontiguousarray(cp.linalg.cholesky(system))
        if self._execution.captured:
            assert self._factors is not None
            self._factors.inverse[...] = inverse
            self._factors.boundary.update(lower)
            return self._factors
        return _Factors(inverse, BoundaryCholesky(lower))

    def _pack(self, rhs: cp.ndarray) -> cp.ndarray:
        """Interleave even/odd bits into [parity pair, load, x index, y index]."""
        count, w = len(rhs), self.width
        fields = rhs.reshape(count, self.n, self.n)
        if self.n != 2*w:
            padded = cp.zeros((count, 2*w, 2*w), dtype=cp.float64)
            padded[:, :self.n, :self.n] = fields
            fields = padded
        blocks = fields.reshape(count, w, 2, w, 2).transpose(2, 4, 0, 1, 3)
        return cp.ascontiguousarray(blocks).reshape(4, count, w, w)

    def _unpack(self, blocks: cp.ndarray) -> cp.ndarray:
        count, w = blocks.shape[1], self.width
        fields = blocks.reshape(2, 2, count, w, w).transpose(2, 3, 0, 4, 1)
        fields = fields.reshape(count, 2*w, 2*w)
        return fields[:, :self.n, :self.n].reshape(count, self.n**2)

    def _backsolve(self, rhs: cp.ndarray) -> cp.ndarray:
        assert self._blas is not None and self._factors is not None
        product = self._blas.product
        qx, qy = self.x.vectors(len(rhs)), self.y.vectors(len(rhs))
        f = product(product(qx, self._pack(rhs), transpose_a=True), qy)
        inverse = self._factors.inverse[:, None]
        boundary = self._factors.boundary
        tx, ty = self.x.trace[:, None, :, None], self.y.trace[:, None, None, :]
        scaled = f*inverse
        edges = cp.concatenate((cp.sum(tx*scaled, axis=2), cp.sum(ty*scaled, axis=3)), axis=2)
        z = cp.ascontiguousarray(self._viscosity*edges)
        boundary.solve_in_place(self._blas, z)
        f -= tx*z[:, :, None, :self.width] + z[:, :, self.width:, None]*ty
        result = product(product(qx, f*inverse), qy, transpose_b=True)
        return self._unpack(result)

    def solve_checked(self, rhs: cp.ndarray, mass: float, viscosity: float) -> tuple[cp.ndarray, cp.ndarray]:
        """Return (potential rows, residual per row) without synchronizing diagnostics."""
        self._validate(rhs)
        if rhs.ndim != 2:
            raise ValueError('Expected magnetic load rows of shape (count, n*n)')
        if not all(_finite(v) and v >= 0 for v in (mass, viscosity)) or mass == viscosity == 0:
            raise ValueError('Expected finite nonnegative shifts, at least one positive')
        if not len(rhs):
            return cp.empty_like(rhs), cp.empty(0, dtype=cp.float64)

        with self._execution:
            if self._blas is None:
                self._blas = BatchBLAS()
            if self._key != (mass, viscosity):
                self._key = None
                self._factors = self._factor(mass, viscosity)
                self._mass.fill(mass)
                self._viscosity.fill(viscosity)
                self._key = mass, viscosity
                self.factorizations += 1
            # The shared graph helper expects (modes, columns). Each replay
            # copies the result out before the workspace is reused.
            result = self._execution.run(self._refined, rhs.T).T
            self.solves += 2
            return result[:, :-1], result[:, -1]

    def _refined(self, columns: cp.ndarray) -> cp.ndarray:
        assert self._blas is not None
        self._blas.bind()
        rhs = columns.T
        # CuPy's @ rebinds its handle during capture. Use the same private
        # strided cuBLAS handle for both the inverse and the original Grams.
        product = self._blas.product
        shape = (1, len(rhs), self.n, self.n)
        gx, gy, hx, hy = (cp.ascontiguousarray(cp.broadcast_to(g, shape))
                          for g in (self.x.g, self.y.g, self.x.h, self.y.h))

        def defect(a: cp.ndarray) -> cp.ndarray:
            z = cp.ascontiguousarray(a).reshape(shape)
            left, right = product(gx, z), product(z, gy)
            m = right*self.x.s[:, None] + left*self.y.s
            k = product(hx, right) + self._mixed*z + product(left, hy)
            return (self._mass*m + self._viscosity*k).reshape(rhs.shape) - rhs

        a = self._backsolve(rhs)
        a -= self._backsolve(defect(a))
        residual = cp.max(cp.abs(defect(a)), axis=1)/(1+cp.max(cp.abs(rhs), axis=1))
        return cp.concatenate((a, residual[:, None]), axis=1).T
