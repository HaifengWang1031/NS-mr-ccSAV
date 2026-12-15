"""Batched Woodbury inversion in the clamped Legendre curl basis.

For each pair of axis parities, the transformed operator is D0 + U U.T.
The two groups of U are diag(cx) ⊗ By and Bx ⊗ diag(cy), with two
boundary modes per axis. See docs/solenoidal.md for the derivation.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import cupy as cp
import numpy as np

from solver.spectral.assembly import Space
from solver.spectral.solenoidal_woodbury import parity_axes

from solver.cuda.blas import BatchBLAS, BoundaryCholesky
from solver.cuda.graph import GraphExecution


class _AxisMatrices(NamedTuple):
    """Eigenvector matrices Q and two-column boundary matrices B, by parity pair."""

    qx: cp.ndarray
    qy: cp.ndarray
    bx: cp.ndarray
    by: cp.ndarray

    def for_columns(self, columns: int) -> _AxisMatrices:
        # A contiguous copy per RHS gives cuBLAS a single regular stride
        # across the leading (parity pair, RHS) batch axes.
        def broadcast(matrix: cp.ndarray) -> cp.ndarray:
            shape = (len(matrix), columns, *matrix.shape[1:])
            return cp.ascontiguousarray(cp.broadcast_to(matrix[:, None], shape))

        return _AxisMatrices(*(broadcast(matrix) for matrix in self))


class _ParityBasis:
    """Pack natural [x, y] indices into equally sized even/odd tensor blocks."""

    def __init__(self, size: int) -> None:
        axes = parity_axes(size)
        self.modes = size-2
        self.parities = len(axes)
        self.width = len(axes[0].eigenvalues)

        # For odd mode counts the shorter parity needs one dummy mode.
        # A positive eigenvalue keeps D0 invertible. Zero Q and B tails
        # decouple the dummy from all physical modes.
        shape = (self.parities, self.width)
        eigenvalues = np.ones(shape)
        eigenvectors = np.zeros((*shape, self.width))
        boundary = np.zeros((*shape, 2))
        for parity, (values, vectors, traces) in enumerate(axes):
            length = len(values)
            eigenvalues[parity, :length] = values
            eigenvectors[parity, :length, :length] = vectors
            boundary[parity, :length] = traces

        # x parity is the outer index, giving (even, even), (even, odd),
        # (odd, even), (odd, odd). At size three only (even, even) exists.
        px, py = np.indices((self.parities, self.parities)).reshape(2, -1)
        self.lambda_x = cp.asarray(eigenvalues[px])
        self.lambda_y = cp.asarray(eigenvalues[py])
        self.matrices = _AxisMatrices(
            cp.asarray(eigenvectors[px]), cp.asarray(eigenvectors[py]),
            cp.asarray(boundary[px]), cp.asarray(boundary[py]),
        )

    def pack(self, rhs: cp.ndarray) -> cp.ndarray:
        """Convert reduced columns to [parity pair, RHS, x index, y index]."""
        columns = rhs.shape[1]
        modes, width, parities = self.modes, self.width, self.parities
        fields = rhs.T.reshape(columns, modes, modes)
        padded_size = parities*width
        if modes != padded_size:
            padded = cp.zeros((columns, padded_size, padded_size), dtype=cp.float64)
            padded[:, :modes, :modes] = fields
            fields = padded
        # Split each mode into its within-parity index and parity bit.
        grouped = fields.reshape(columns, width, parities, width, parities).transpose(2, 4, 0, 1, 3)
        return cp.ascontiguousarray(grouped).reshape(parities**2, columns, width, width)

    def unpack(self, blocks: cp.ndarray) -> cp.ndarray:
        """Interleave the parity groups and return one unpadded row per RHS."""
        columns = blocks.shape[1]
        modes, width, parities = self.modes, self.width, self.parities
        grouped = blocks.reshape(parities, parities, columns, width, width).transpose(2, 3, 0, 4, 1)
        fields = grouped.reshape(columns, parities*width, parities*width)
        return fields[:, :modes, :modes].reshape(columns, modes*modes)


class _ShiftFactors(NamedTuple):
    inverse_diagonal: cp.ndarray
    scale_x: cp.ndarray
    scale_y: cp.ndarray
    boundary: BoundaryCholesky


def _row_grams(boundary: cp.ndarray) -> cp.ndarray:
    """Flatten each two-by-two row outer product for a batched contraction."""
    products = boundary[..., :, None]*boundary[..., None, :]
    return products.reshape(*boundary.shape[:2], 4)


class WoodburySolver:
    """Cache the last exact shift. Each solve handles all parities and RHS columns."""

    def __init__(self, space: Space) -> None:
        self._basis = _ParityBasis(space.size)
        self._blas = BatchBLAS()
        matrices = self._basis.matrices
        self._pair_axes: _AxisMatrices | None = matrices.for_columns(2)
        self._grams_x = _row_grams(matrices.bx)
        self._grams_y = _row_grams(matrices.by)

        sx, sy = 2/space.lx, 2/space.ly
        self._ax, self._ay = sx**2, sy**2
        self._inverse_jacobian = sx*sy
        # Each derivative pairs with the value Gram of the opposite axis.
        lambda_x = self._basis.lambda_x[:, :, None]
        lambda_y = self._basis.lambda_y[:, None, :]
        self._spectral_sum = self._ax*lambda_y + self._ay*lambda_x
        self._eigenvalue_product = lambda_x*lambda_y

        self._key: tuple[float, float] | None = None
        self._shift: _ShiftFactors | None = None
        # The full momentum residual inside the graph must use the current
        # shift too. Python floats would freeze their first values at capture.
        self.mass = cp.empty((), dtype=cp.float64)
        self.viscosity = cp.empty((), dtype=cp.float64)
        self._execution = GraphExecution()
        self.factorizations = 0
        self.solves = 0

    def close(self) -> None:
        self._execution.close()
        self._pair_axes = None
        self._blas.close()
        self._key = None
        self._shift = None

    def _boundary_matrix(self, inverse_diagonal: cp.ndarray, scale_x: cp.ndarray,
                         scale_y: cp.ndarray) -> cp.ndarray:
        """Assemble I + U.T D0^{-1} U directly in two-by-two tiles."""
        blocks, width = len(inverse_diagonal), self._basis.width
        system = cp.zeros((blocks, 4*width, 4*width), dtype=cp.float64)

        # The first group has a 2x2 Gram per x index, the second per y index.
        gram_x = (inverse_diagonal @ self._grams_y)*scale_x[..., None]**2
        gram_y = (inverse_diagonal.swapaxes(1, 2) @ self._grams_x)*scale_y[..., None]**2
        diagonal = cp.concatenate((gram_x, gram_y), axis=1).reshape(blocks, 2*width, 2, 2)
        indices = cp.arange(2*width)
        tiles = system.reshape(blocks, 2*width, 2, 2*width, 2).swapaxes(2, 3)
        tiles[:, indices, indices] = diagonal + cp.eye(2)

        # The cross tile at (i,j) is D0^{-1}[i,j] times the outer product
        # of cy[j] By[j,:] and cx[i] Bx[i,:], in that order.
        scaled_bx = self._basis.matrices.bx*scale_x[..., None]
        scaled_by = self._basis.matrices.by*scale_y[..., None]
        cross = inverse_diagonal[..., None, None]*scaled_bx[:, :, None, None, :]*scaled_by[:, None, :, :, None]
        tiles[:, :width, width:] = cross
        tiles[:, width:, :width] = cross.transpose(0, 2, 1, 4, 3)
        return system

    def _factor(self, mass: float, viscosity: float) -> _ShiftFactors:
        """Build D0^{-1}, the boundary scales cx and cy, and the small Cholesky factors."""
        s = self._spectral_sum
        inverse_diagonal = 1./(s*(mass*self._eigenvalue_product + viscosity*s))
        scale_x = cp.sqrt(self._ax*(mass*self._basis.lambda_x + viscosity*self._ax))
        scale_y = cp.sqrt(self._ay*(mass*self._basis.lambda_y + viscosity*self._ay))
        system = self._boundary_matrix(inverse_diagonal, scale_x, scale_y)
        lower = cp.ascontiguousarray(cp.linalg.cholesky(system))

        if self._execution.captured:
            # A replay must see the new shift at the captured device addresses.
            assert self._shift is not None
            self._shift.inverse_diagonal[...] = inverse_diagonal
            self._shift.scale_x[...] = scale_x
            self._shift.scale_y[...] = scale_y
            self._shift.boundary.update(lower)
            return self._shift
        return _ShiftFactors(inverse_diagonal, scale_x, scale_y, BoundaryCholesky(lower))

    def solve_refined(self, load: cp.ndarray, mass: float, viscosity: float,
                      solve_pair: Callable[[cp.ndarray], cp.ndarray]) -> cp.ndarray:
        """Run one checked Stokes batch, including both applications of the inverse."""
        if self._pair_axes is None:
            raise RuntimeError('CUDA Woodbury solver was closed')
        if (not isinstance(load, cp.ndarray) or load.dtype != cp.float64 or load.ndim != 2
                or load.shape[1] != 2*(self._basis.modes+2)**2 or not len(load)
                or load.device != self._basis.matrices.qx.device):
            raise ValueError('Expected nonempty FP64 velocity loads on the model device')

        with self._execution:
            if self._key != (mass, viscosity):
                self._key = None
                self._shift = self._factor(mass, viscosity)
                self.mass.fill(mass)
                self.viscosity.fill(viscosity)
                self._key = mass, viscosity
                self.factorizations += 1
            result = self._execution.run_pair(solve_pair, load.T)
            self.solves += 2
            return result

    def apply(self, rhs: cp.ndarray) -> cp.ndarray:
        """Change basis, apply the boundary correction, and return to curl coordinates."""
        shift = self._shift
        assert shift is not None
        fields = self._basis.pack(rhs)
        blocks, columns, width, _ = fields.shape
        self._blas.bind()
        product = self._blas.product
        matrices = self._pair_axes if columns == 2 else self._basis.matrices.for_columns(columns)
        assert matrices is not None
        qx, qy, bx, by = matrices
        cx = shift.scale_x[:, None, :, None]
        cy = shift.scale_y[:, None, :, None]

        # f = Qx.T rhs Qy and v = D0^{-1} f.
        transformed = product(product(qx, fields, transpose_a=True), qy)
        scaled = transformed * shift.inverse_diagonal[:, None]

        # Solve (I + U.T D0^{-1} U) w = U.T v. Each group of w has shape
        # [parity pair, RHS, axis index, boundary mode].
        rhs_x = product(scaled, by)*cx
        rhs_y = product(scaled, bx, transpose_a=True)*cy
        boundary = cp.ascontiguousarray(cp.concatenate((rhs_x, rhs_y), axis=2)).reshape(blocks, columns, 4*width)
        shift.boundary.solve_in_place(self._blas, boundary)
        wx, wy = boundary.reshape(blocks, columns, 2, width, 2).transpose(2, 0, 1, 3, 4)

        # Subtract both parts of U w in place, then apply Qx D0^{-1}(f-U w) Qy.T.
        product(wx*cx, by, transpose_b=True, subtract_from=transformed)
        product(bx, wy*cy, transpose_b=True, subtract_from=transformed)
        solved = product(product(qx, transformed*shift.inverse_diagonal[:, None]), qy, transpose_b=True)
        return (self._basis.unpack(solved)*self._inverse_jacobian).T
