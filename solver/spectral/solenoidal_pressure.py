"""Recover a stage multiplier from the full weak momentum defect, without a Poisson solve.

Write w = W p for the plain Legendre moments and D for the *coefficient*
divergence. The equation A u - F = D.T w gives differences between moments
two indices apart. Four corner nodes are isolated; the rest form four connected
parity classes. Pin the corners and the upper interior 2 by 2 block to zero.
The latter pins do not change any pressure of degree <= n-2 in both directions.
"""
from typing import Any

import numpy as np

from .assembly import Space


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
        orders = 2*xp.arange(n+2, dtype=xp.float64) + 1
        self.weights = (space.lx*space.ly / (orders[:, None]*orders[None, :])).ravel()
        self.dx = (2/space.lx)*orders[1:-1, None]
        self.dy = (2/space.ly)*orders[None, 1:-1]

    def recover(self, defect: Any) -> Any:
        """Input rows are weak A u - F. Output rows are (n+2)^2 pressure coefficients."""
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
