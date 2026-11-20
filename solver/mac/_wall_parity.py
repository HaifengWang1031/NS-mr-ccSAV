"""Exact parity decomposition of perpendicular MAC wall interactions."""
from collections.abc import Callable

import numpy as np

from .grid import Array


def parity_cross_action(weight: Array, cx: Array, cy: Array) -> Callable[[Array, Array], tuple[Array, Array]]:
    """Pack contiguous cross blocks once per shift; retain both wall reflections."""
    parities = (slice(0, None, 2), slice(1, None, 2))
    signs = (-1., 1.)  # Zero-based storage starts at sine mode one.
    blocks = tuple((x, y, signs[i], signs[j], np.ascontiguousarray(
        -weight[y, x]*cy[0, y, None]*cx[0, None, x],
    )) for i, x in enumerate(parities) for j, y in enumerate(parities))

    def apply(u: Array, v: Array) -> tuple[Array, Array]:
        du, dv = np.zeros_like(u), np.zeros_like(v)
        for x, y, sx, sy, block in blocks:
            a = block.T @ (v[0, y]+sx*v[1, y])
            b = block @ (u[0, x]+sy*u[1, x])
            du[0, x] += a
            du[1, x] += sy*a
            dv[0, y] += b
            dv[1, y] += sx*b
        return du, dv

    return apply
