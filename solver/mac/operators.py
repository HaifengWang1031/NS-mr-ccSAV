"""Compatible sparse matrices and packed stencils for the same no-slip MAC grid."""

from functools import cached_property

import numpy as np
import scipy.sparse as sp

from .grid import Array, MACGrid
from .kernels import (
    packed_divergence,
    packed_divergence_transpose_vector,
    packed_divergence_vector,
    packed_laplacian,
)


def _laplacian_1d(n: int, spacing: float, half_cell_wall: bool) -> sp.csr_matrix:
    diagonal = np.full(n, 2.0)
    if half_cell_wall:
        diagonal[[0, -1]] = 3.0
    return sp.diags([-np.ones(n - 1), diagonal, -np.ones(n - 1)], [-1, 0, 1], format='csr') / spacing**2


class MACOperators:
    def __init__(self, grid: MACGrid, *, matrix_free: bool = False) -> None:
        self.grid = grid
        self._matrix_free = matrix_free
        if not matrix_free:
            # Keep eager assembly for the existing sparse/direct path.
            _ = self.K, self.D, self.G

    @cached_property
    def K(self) -> sp.csr_matrix:
        grid = self.grid
        nx, ny = grid.nx, grid.ny
        ku = sp.kron(sp.eye(ny), _laplacian_1d(nx - 1, grid.hx, False)) + sp.kron(
            _laplacian_1d(ny, grid.hy, True), sp.eye(nx - 1)
        )
        kv = sp.kron(sp.eye(ny - 1), _laplacian_1d(nx, grid.hx, True)) + sp.kron(
            _laplacian_1d(ny - 1, grid.hy, False), sp.eye(nx)
        )
        return sp.block_diag([ku, kv], format='csr')

    @cached_property
    def D(self) -> sp.csr_matrix:
        grid = self.grid
        nx, ny = grid.nx, grid.ny
        rows, cols, values = [], [], []
        for j in range(ny):
            for i in range(nx):
                entries = []
                if i < nx - 1:
                    entries.append((j * (nx - 1) + i, 1 / grid.hx))
                if i > 0:
                    entries.append((j * (nx - 1) + i - 1, -1 / grid.hx))
                if j < ny - 1:
                    entries.append((grid.nu + j * nx + i, 1 / grid.hy))
                if j > 0:
                    entries.append((grid.nu + (j - 1) * nx + i, -1 / grid.hy))
                for col, value in entries:
                    rows.append(j * nx + i)
                    cols.append(col)
                    values.append(value)
        return sp.csr_matrix((values, (rows, cols)), shape=(grid.np, grid.size))

    @cached_property
    def G(self) -> sp.csr_matrix:
        return -self.D.T.tocsr()

    def apply_K(self, velocity: Array) -> Array:
        """Apply the velocity Laplacian to a vector or a matrix of packed columns."""
        if not self._matrix_free:
            return np.asarray(self.K @ velocity)
        grid = self.grid
        if velocity.ndim not in (1, 2) or velocity.shape[0] != grid.size:
            raise ValueError('Invalid packed velocity shape')
        columns = velocity[:, None] if velocity.ndim == 1 else velocity
        out = packed_laplacian(columns, grid.nx, grid.ny, grid.hx, grid.hy)
        return out.reshape(velocity.shape)

    def apply_D(self, velocity: Array) -> Array:
        if not self._matrix_free:
            return np.asarray(self.D @ velocity)
        grid = self.grid
        if velocity.ndim not in (1, 2) or velocity.shape[0] != grid.size:
            raise ValueError('Invalid packed velocity shape')
        if velocity.ndim == 2:
            return packed_divergence(velocity, grid.nx, grid.ny, grid.hx, grid.hy)
        return packed_divergence_vector(velocity, grid.nx, grid.ny, grid.hx, grid.hy)

    def apply_G(self, pressure: Array) -> Array:
        q = pressure.ravel()
        if not self._matrix_free:
            return np.asarray(self.G @ q)
        if q.size != self.grid.np:
            raise ValueError('Invalid MAC pressure shape')
        grid = self.grid
        return -packed_divergence_transpose_vector(q, grid.nx, grid.ny, grid.hx, grid.hy)
