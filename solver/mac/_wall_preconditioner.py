"""Wall corrections to the free-slip MAC pressure Schur inverse."""
from collections.abc import Callable

import numpy as np
from numba import njit

from ._transforms import TensorTransforms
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


def _wall_matrix(trace: Array, weight: Array, h: float) -> Array:
    # The end walls have identical diagonal entries and couple only within a mode.
    blocks = np.einsum('ay,yx,by->xab', trace, weight, trace)
    blocks[:, (0, 1), (0, 1)] += h**2 / 2
    return blocks


def _wall_blocks(trace: Array, weight: Array, h: float) -> Array:
    return np.linalg.inv(_wall_matrix(trace, weight, h))


@njit(cache=True)
def _cross_action(
    weight: Array, cx: Array, cy: Array, u: Array, v: Array,
) -> tuple[Array, Array]:
    """Apply both perpendicular-wall blocks in one pass over the vertex modes."""
    du, dv = np.zeros_like(u), np.empty_like(v)
    for j in range(weight.shape[0]):
        vy0, vy1 = v[0, j], v[1, j]
        y0, y1 = cy[0, j], cy[1, j]
        a0, a1 = 0., 0.
        for i in range(weight.shape[1]):
            x0, x1 = cx[0, i], cx[1, i]
            w = -weight[j, i]  # The v component of the vertex curl has a minus sign.
            f = w * (x0 * vy0 + x1 * vy1)
            du[0, i] += y0 * f
            du[1, i] += y1 * f
            t = w * (y0 * u[0, i] + y1 * u[1, i])
            a0 += x0 * t
            a1 += x1 * t
        dv[0, j], dv[1, j] = a0, a1
    return du, dv


@njit(cache=True)
def _backfill(
    src: Array, poisson: Array, diagonal: Array, viscosity: float,
    px: Array, py: Array, u: Array, v: Array,
) -> None:
    """Lift both pairs directly into the owned forward DCT buffer."""
    for j in range(src.shape[0]):
        y0, y1 = py[0, j], py[1, j]
        v0, v1 = v[0, j], v[1, j]
        for i in range(src.shape[1]):
            lift_u = y0 * u[0, i] + y1 * u[1, i]
            lift_v = px[0, i] * v0 + px[1, i] * v1
            correction = (lift_u + lift_v) * poisson[j, i] * viscosity
            src[j, i] = src[j, i] * diagonal[j, i] + correction


class WallPairPreconditioner:
    """Add the no-slip tangential penalty to the free-slip inverse.

    With E the tangential wall trace, W the wall penalty 2/h_normal², and C
    the vertex curl, the exact inverse correction is viscosity * T.T J⁻¹ T,
    where T = E D.T (D D.T)^dagger and
    J = W⁻¹ + E C [L_vertex (mass/viscosity + L_vertex)]⁻¹ C.T E.T.
    The parallel-wall part J0 separates into one 2×2 system per sine mode.
    In wall_cross mode, approximate J⁻¹ by J0⁻¹ - J0⁻¹ (J-J0) J0⁻¹.
    The normalized off-diagonal part X has eigenvalues in ± pairs, and
    I+X is SPD since J is SPD, so I-X is SPD as well. The Schur action and
    final no-slip residuals are unchanged in either mode.
    """

    def __init__(self, grid: MACGrid, eigenvalues: Array, transforms: TensorTransforms, *,
                 cross: bool = False) -> None:
        self._grid = grid
        self._cross = cross
        self._transforms = transforms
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
        self._apply = None  # Release the previous shift's weights before allocating new ones.
        vertex = self._vertex
        weight = mass / viscosity + vertex
        np.reciprocal(weight, out=weight)
        weight /= vertex
        grid = self._grid
        cx, cy = self._cx, self._cy
        u_inv = _wall_blocks(cy, weight, grid.hy)
        v_inv = _wall_blocks(cx, weight.T, grid.hx)
        cross_weight = weight if self._cross else None
        poisson = self._poisson
        diagonal = mass * poisson + viscosity
        diagonal[0, 0] = 0
        px, py = self._px, self._py
        sx, sy = self._sx, self._sy
        transform = self._transforms.transform

        def apply(rhs: Array) -> Array:
            src = transform(rhs.reshape(grid.ny, grid.nx, 1), ('dct2', 'dct2'),
                            inverse=False, overwrite=False)[:, :, 0]
            src[0, 0] = 0
            # Form the pressure traces of T, then add their adjoint lifting in
            # the same DCT basis: no extra forward or backward transform.
            potential = poisson * src
            bu = (py @ potential[:, 1:]) * sx
            bv = (px @ potential[1:, :].T) * sy
            del potential
            zu = np.einsum('iab,bi->ai', u_inv, bu)
            zv = np.einsum('iab,bi->ai', v_inv, bv)
            if cross_weight is not None:
                du, dv = _cross_action(cross_weight, cx, cy, zu, zv)
                zu -= np.einsum('iab,bi->ai', u_inv, du)
                zv -= np.einsum('iab,bi->ai', v_inv, dv)
            # Tangential derivatives have no constant mode. Pad the wall
            # coefficients, not the full-grid lifts, before the fused pass.
            u = np.empty_like(px)
            v = np.empty_like(py)
            u[:, 0] = v[:, 0] = 0.
            u[:, 1:] = zu * sx
            v[:, 1:] = zv * sy
            _backfill(src, poisson, diagonal, viscosity, px, py, u, v)
            return transform(src[:, :, None], ('dct2', 'dct2'), inverse=True, overwrite=True).ravel()

        self._shift, self._apply = key, apply
        return apply
