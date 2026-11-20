"""Exact parity decomposition of perpendicular MAC wall interactions."""
from collections.abc import Callable

import numpy as np
from numba import njit

from .grid import Array


@njit(cache=True)
def _build_blocks(weight: Array, viscosity: float, cx: Array, cy: Array,
                  hx: float, hy: float, blocks: tuple[Array, Array, Array, Array]
                  ) -> tuple[Array, Array]:
    ny, nx = weight.shape
    u = np.zeros((nx, 2, 2))
    v = np.zeros((ny, 2, 2))
    for j in range(ny):
        for i in range(nx):
            w = viscosity*weight[j, i]
            blocks[2*(i % 2)+j % 2][j//2, i//2] = -w*cy[0, j]*cx[0, i]
            for a in range(2):
                for b in range(2):
                    u[i, a, b] += cy[a, j]*w*cy[b, j]
                    v[j, a, b] += cx[a, i]*w*cx[b, i]
    for i in range(nx):
        u[i, 0, 0] += hy**2/2
        u[i, 1, 1] += hy**2/2
    for j in range(ny):
        v[j, 0, 0] += hx**2/2
        v[j, 1, 1] += hx**2/2
    return u, v


def parity_wall_system(weight: Array, viscosity: float, cx: Array, cy: Array,
                       hx: float, hy: float
                       ) -> tuple[Array, Array, Callable[[Array, Array], tuple[Array, Array]]]:
    """Assemble both diagonal wall pairs and all parity blocks in one pass."""
    ny, nx = weight.shape
    packed = (np.empty(((ny+1)//2, (nx+1)//2)), np.empty((ny//2, (nx+1)//2)),
              np.empty(((ny+1)//2, nx//2)), np.empty((ny//2, nx//2)))
    ub, vb = _build_blocks(weight, viscosity, cx, cy, hx, hy, packed)
    parities = (slice(0, None, 2), slice(1, None, 2))
    signs = (-1., 1.)  # Zero-based storage starts at sine mode one.
    blocks = tuple((x, y, signs[i], signs[j], packed[2*i+j])
                   for i, x in enumerate(parities) for j, y in enumerate(parities))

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

    return ub, vb, apply
