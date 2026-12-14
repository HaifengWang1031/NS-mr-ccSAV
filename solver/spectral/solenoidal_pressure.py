"""Recover a stage multiplier from the full weak momentum defect, without a Poisson solve.

Write w = W p for the plain Legendre moments and D for the *coefficient*
divergence. The equation A u - F = D.T w gives differences between moments
two indices apart. Four corner nodes are isolated; the rest form four connected
parity classes. Pin the corners and the upper interior 2 by 2 block to zero.
The latter pins do not change any pressure of degree <= n-2 in both directions.
"""
from typing import Any

import numpy as np
from numba import config, njit
from scipy import sparse as sp

from .assembly import Array, Space


@njit(cache=True, error_model='numpy')
def _recover_cpu(fields: Array, dx: Array, dy: Array, weights: Array) -> Array:
    """Integrate each parity directly into its output, without full-grid temporaries."""
    count, _, n, _ = fields.shape
    result = np.empty((count, n+2, n+2))
    for b in range(count):
        x, y, w = fields[b, 0], fields[b, 1], result[b]
        # Two columns through the pinned 2 by 2 block fix all row constants.
        for j in (n-1, n):
            w[n-1, j] = w[n, j] = 0.
            for i in range(n-2, 0, -1):
                w[i, j] = w[i+2, j] - y[i, j-1]/dy[0, j-1]

        # Add each constant after the prefix sum, as in the array formulation.
        for i in range(1, n+1):
            scale = dx[i-1, 0]
            for anchor in (n-1, n):
                total = 0.
                for j in range(anchor-2, -1, -2):
                    total -= x[i-1, j]/scale
                    w[i, j] = total + w[i, anchor]
            w[i, n+1] = x[i-1, n-1]/scale + w[i, n-1]

        w[0, 0] = w[0, n+1] = w[n+1, 0] = w[n+1, n+1] = 0.
        for j in range(1, n+1):
            w[0, j] = w[2, j] - y[0, j-1]/dy[0, j-1]
            w[n+1, j] = w[n-1, j] + y[n-1, j-1]/dy[0, j-1]

    coefficients = result.reshape(count, (n+2)**2)
    for b in range(count):
        for i in range(weights.size):
            coefficients[b, i] /= weights[i]
    return coefficients


def _integrate(jumps: Any, xp: Any) -> Any:
    """Invert w[..., 2:] - w[..., :-2] with w[n-1] = w[n] = 0."""
    n = jumps.shape[-1]
    values = xp.zeros((*jumps.shape[:-1], n+2), dtype=jumps.dtype)
    for start in (n-2, n-3):
        values[..., start::-2] = -xp.cumsum(jumps[..., start::-2], axis=-1)
    values[..., -1] = jumps[..., -1]
    return values


class PressureRecovery:
    """Batched pressure reconstruction for NumPy or device-resident CuPy arrays."""

    def __init__(self, space: Space, xp: Any = np) -> None:
        self.n = n = space.size
        self.xp = xp
        self._cpu_scan = xp is np and n >= 3 and not getattr(config, 'DISABLE_JIT', False)
        orders = 2*xp.arange(n+2, dtype=xp.float64) + 1
        self.weights = (space.lx*space.ly / (orders[:, None]*orders[None, :])).ravel()
        self.dx = (2/space.lx)*orders[1:-1, None]
        self.dy = (2/space.ly)*orders[None, 1:-1]

    def recover(self, defect: Any) -> Any:
        """Input rows are weak A u - F. Output rows are (n+2)^2 pressure coefficients."""
        if self._cpu_scan and defect.dtype == np.float64:
            fields = defect.reshape(len(defect), 2, self.n, self.n)
            return _recover_cpu(fields, self.dx, self.dy, self.weights)
        return self._recover_array(defect)

    def recover_checked(self, defect: Array, loads: Array, divergence: sp.csr_matrix) -> tuple[Array, Array]:
        """CPU pressure and scaled full momentum residual for each right-hand side."""
        if loads.shape != defect.shape:
            raise ValueError('Expected one weak load row per momentum defect row')
        pressure = self.recover(defect)
        transpose = divergence.T
        errors = np.empty(len(pressure))
        # Independent sparse matvecs keep the reduction along contiguous rows.
        for i, p in enumerate(pressure):
            remainder = defect[i] - transpose @ (self.weights*p)
            errors[i] = np.max(np.abs(remainder))/(1 + np.max(np.abs(loads[i])))
        return pressure, errors

    def _recover_array(self, defect: Any) -> Any:
        """Vectorized reconstruction for CuPy and other NumPy dtypes."""
        n = self.n
        x, y = defect.reshape(-1, 2, n, n).transpose(1, 0, 2, 3)
        along_y, along_x = x/self.dx, y/self.dy
        # Integrate every interior row in y. Two columns suffice to link
        # adjacent same-parity rows and determine the integration constants.
        rows = _integrate(along_y, self.xp)
        anchors = _integrate(along_x[:, :, -2:].swapaxes(1, 2), self.xp)
        for k in (0, 1):
            rows[:, :, (n-1+k)%2::2] += anchors[:, k, 1:-1, None]
        w = self.xp.zeros((len(defect), n+2, n+2), dtype=defect.dtype)
        w[:, 1:-1, :] = rows
        w[:, 0, 1:-1] = w[:, 2, 1:-1] - along_x[:, 0, :]
        w[:, -1, 1:-1] = w[:, -3, 1:-1] + along_x[:, -1, :]
        return w.reshape(len(defect), -1)/self.weights
