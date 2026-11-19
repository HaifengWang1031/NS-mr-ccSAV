"""Parallel-wall approximation of the inverse no-slip MAC pressure Schur complement."""
from collections.abc import Callable

import numpy as np
from scipy.fft import dctn, idctn

from .grid import Array, MACGrid


def _pressure_edges(n: int) -> Array:
    modes = np.arange(n)
    first = np.sqrt(2 / n) * np.cos(np.pi * modes / (2 * n))
    first[0] = 1 / np.sqrt(n)
    return np.stack((first, first * (-1.) ** modes))


def _curl_edges(n: int, h: float) -> Array:
    modes = np.arange(1, n)
    first = np.sqrt(2 / n) * np.sin(np.pi * modes / n) / h
    return np.stack((first, first * (-1.) ** modes))


def _wall_blocks(trace: Array, weight: Array, h: float) -> Array:
    # The end walls have identical diagonal entries and couple only within a mode.
    blocks = np.einsum('ay,yx,by->xab', trace, weight, trace)
    blocks[:, (0, 1), (0, 1)] += h**2 / 2
    return np.linalg.inv(blocks)


class WallPairPreconditioner:
    """Add the no-slip tangential penalty to the free-slip inverse.

    With E the tangential wall trace, W the wall penalty 2/h_normal², and C
    the vertex curl, the exact inverse correction is viscosity * T.T J⁻¹ T,
    where T = E D.T (D D.T)^dagger and
    J = W⁻¹ + E C [L_vertex (mass/viscosity + L_vertex)]⁻¹ C.T E.T.
    Drop only the blocks of J coupling perpendicular walls. The two remaining
    principal blocks are SPD and separate into one 2×2 system per sine mode.
    The true Schur action and the final no-slip residuals are unchanged.
    """

    def __init__(self, grid: MACGrid, eigenvalues: Array) -> None:
        self._grid = grid
        self._vertex = eigenvalues[1:, 1:]
        self._poisson = np.zeros_like(eigenvalues)
        np.divide(1., eigenvalues, out=self._poisson, where=eigenvalues != 0)
        self._px, self._py = _pressure_edges(grid.nx), _pressure_edges(grid.ny)
        self._sx = np.sqrt(eigenvalues[0, 1:])
        self._sy = np.sqrt(eigenvalues[1:, 0])
        self._cx, self._cy = _curl_edges(grid.nx, grid.hx), _curl_edges(grid.ny, grid.hy)
        self._shift: tuple[float, float] | None = None
        self._apply: Callable[[Array], Array] | None = None

    def for_shift(self, mass: float, viscosity: float) -> Callable[[Array], Array]:
        """Keep just the last positive-viscosity shift, shared by SDIRK stages."""
        key = mass, viscosity
        if self._shift == key and self._apply is not None:
            return self._apply
        vertex = self._vertex
        weight = mass / viscosity + vertex
        np.reciprocal(weight, out=weight)
        weight /= vertex
        grid = self._grid
        u_inv = _wall_blocks(self._cy, weight, grid.hy)
        v_inv = _wall_blocks(self._cx, weight.T, grid.hx)
        poisson = self._poisson
        diagonal = mass * poisson + viscosity
        diagonal[0, 0] = 0
        px, py = self._px, self._py
        sx, sy = self._sx, self._sy

        def apply(rhs: Array) -> Array:
            src = dctn(rhs.reshape(grid.ny, grid.nx), type=2, norm='ortho')
            src[0, 0] = 0
            # Form the pressure traces of T, then add their adjoint lifting in
            # the same DCT basis: no extra forward or backward transform.
            potential = poisson * src
            bu = (py @ potential[:, 1:]) * sx
            bv = (px @ potential[1:, :].T) * sy
            del potential
            zu = np.einsum('iab,bi->ai', u_inv, bu)
            zv = np.einsum('iab,bi->ai', v_inv, bv)
            work = np.empty_like(src)
            work[:, 0] = 0
            work[:, 1:] = py.T @ (zu * sx)
            work[1:, :] += (px.T @ (zv * sy)).T
            work *= poisson
            work *= viscosity
            src *= diagonal
            work += src
            return idctn(work, type=2, norm='ortho', overwrite_x=True).ravel()

        self._shift, self._apply = key, apply
        return apply
