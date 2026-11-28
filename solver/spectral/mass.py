"""Exact tensor mass inverse using the two one-dimensional banded factors."""
import numpy as np
from numba import njit
from scipy.linalg import cholesky_banded, cho_solve_banded

from . import basis
from .assembly import Array, Space


@njit(cache=True)
def _solve_second_band(values: Array, x: Array, y: Array, dx: Array, dy: Array) -> None:
    """Solve along both axes in place. Cholesky has only the diagonal and offset two."""
    n = values.shape[0]
    for i in range(n):
        d = dx[i]
        if i >= 2:
            e = x[2, i-2]
            for j in range(n):
                values[i, j] = (values[i, j]-e*values[i-2, j])*d
        else:
            for j in range(n):
                values[i, j] *= d
    for i in range(n-1, -1, -1):
        d = dx[i]
        if i+2 < n:
            e = x[2, i]
            for j in range(n):
                values[i, j] = (values[i, j]-e*values[i+2, j])*d
        else:
            for j in range(n):
                values[i, j] *= d
    for i in range(n):
        values[i, 0] *= dy[0]
        values[i, 1] *= dy[1]
        for j in range(2, n):
            values[i, j] = (values[i, j]-y[2, j-2]*values[i, j-2])*dy[j]
        values[i, n-1] *= dy[n-1]
        values[i, n-2] *= dy[n-2]
        for j in range(n-3, -1, -1):
            values[i, j] = (values[i, j]-y[2, j]*values[i, j+2])*dy[j]


class TensorMass:
    def __init__(self, space: Space) -> None:
        self.size = space.size
        reference = basis.mass_reference(self.size)
        # Lower-band storage: diagonal in row 0, distance-two entries in row 2.
        band = np.zeros((3, self.size))
        band[0] = np.diag(reference)
        if self.size > 2:
            band[2, :-2] = np.diag(reference, k=-2)
        self.x = cholesky_banded(band * basis.mass_scale(space.lx), lower=True)
        self.y = cholesky_banded(band * basis.mass_scale(space.ly), lower=True)
        self._inverse_diagonal = (1./self.x[0], 1./self.y[0]) if self.size >= 128 else None

    def solve(self, load: Array) -> Array:
        """Row-major [x mode,y mode] coefficients, without forming an inverse."""
        values = np.asarray(load).reshape(self.size, self.size)
        if self._inverse_diagonal is not None and values.dtype == np.float64:
            if not np.isfinite(values).all():
                raise ValueError('array must not contain infs or NaNs')
            result = values.copy()
            _solve_second_band(result, self.x, self.y, *self._inverse_diagonal)
            return result.reshape(-1)
        left = cho_solve_banded((self.x, True), values)
        result = cho_solve_banded((self.y, True), left.T).T
        return result.reshape(-1)
