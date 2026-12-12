"""Exact diagonal-plus-boundary solve for the clamped Legendre curl space."""
from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh_tridiagonal

from .assembly import Array, Space


class _Axis(NamedTuple):
    eigenvalues: Array
    vectors: Array
    boundary: Array


def parity_axes(n: int) -> tuple[_Axis, ...]:
    """Return (w, Q, B) for each nonempty even/odd block of the clamped basis.

    For the value, first and second derivative Gram matrices G, H, L we have
    Q.T L Q = I, Q.T H Q = diag(w), Q.T G Q = diag(w**2) + B B.T.
    The b_i'' span Legendre degrees 2 through n-1. Projecting b_i onto that
    span gives H L^{-1} H by parts. The omitted degrees 0, 1, n, n+1 give
    two boundary modes per parity, including when the block has one row.
    """
    if type(n) is not int or n < 3:
        raise ValueError('Expected at least three Legendre modes')
    axes = []
    for parity in range(min(2, n-2)):
        # b_i' = -phi_{i+1}, b_i'' = (2i+5) P_{i+2}. Scale by L^{-1/2}.
        d = 2*np.arange(parity, n-2, 2, dtype=float) + 5
        diagonal = 2/(d*d-4)
        off = -1/((d[:-1]+2)*np.sqrt(d[:-1]*d[1:]))
        w, vectors = eigh_tridiagonal(diagonal, off, lapack_driver='stev')
        q = vectors/np.sqrt(2*d[:, None])
        # Only b_first and b_last contain the missing low and high degrees.
        low = np.sqrt(2/(d[0]-4))/(d[0]-2)
        high = np.sqrt(2/(d[-1]+4))/(d[-1]+2)
        boundary = np.column_stack((low*q[0], high*q[-1]))
        axes.append(_Axis(w, q, boundary))
    return tuple(axes)


def _boundary_factor(inverse: Array, cx: Array, cy: Array, bx: Array, by: Array) -> tuple[Array, bool]:
    """Cholesky of I + U.T D^{-1} U for one pair of parities.

    U = [diag(cx) ⊗ by, bx ⊗ diag(cy)], with the second group ordered by
    y index then boundary mode. Each grid entry touches just four columns.
    """
    nx, ny = inverse.shape
    cut = 2*nx
    system = np.eye(2*(nx+ny), order='F')
    ix = 2*np.arange(nx)
    iy = cut + 2*np.arange(ny)
    for r in (0, 1):
        for t in (0, 1):
            # The diagonal blocks consist of independent two-by-two Grams.
            system[ix+r, ix+t] += cx**2 * (inverse @ (by[:, r]*by[:, t]))
            system[iy+r, iy+t] += cy**2 * ((bx[:, r]*bx[:, t]) @ inverse)
            # Cholesky reads only the upper triangle.
            system[r:cut:2, cut+t::2] = inverse * (cx*bx[:, t])[:, None] * (cy*by[:, r])[None, :]
    return cho_factor(system, lower=False, overwrite_a=True)


class _Block:
    def __init__(self, x: _Axis, y: _Axis, a: float, b: float, mass: float, viscosity: float) -> None:
        wx, self.qx, self.bx = x
        wy, self.qy, self.by = y
        # a and b are squared physical derivative scales. The x derivative
        # pairs with the y value Gram, hence the crossed eigenvalue indices.
        s = a*wy[None, :] + b*wx[:, None]
        self.inverse = 1/(s*(mass*wx[:, None]*wy[None, :] + viscosity*s))
        self.cx = np.sqrt(a*(mass*wx + viscosity*a))
        self.cy = np.sqrt(b*(mass*wy + viscosity*b))
        self.factor = _boundary_factor(self.inverse, self.cx, self.cy, self.bx, self.by)

    def solve(self, rhs: Array) -> Array:
        """Apply Q D^{-1} (f - U z) to all columns, with f = Q.T rhs."""
        # Axis order is (RHS, x, y). Each edge has two boundary coefficients.
        count, nx, ny = rhs.shape
        f = self.qx.T @ rhs @ self.qy
        scaled = f*self.inverse
        edge_x = (scaled @ self.by)*self.cx[:, None]
        edge_y = (scaled.swapaxes(1, 2) @ self.bx)*self.cy[:, None]
        edge = np.concatenate((edge_x.reshape(count, 2*nx), edge_y.reshape(count, 2*ny)), axis=1)
        # The factor was checked on construction. Check the final field once.
        z = cho_solve(self.factor, edge.T, overwrite_b=True, check_finite=False).T
        zx = z[:, :2*nx].reshape(count, nx, 2)*self.cx[:, None]
        zy = z[:, 2*nx:].reshape(count, ny, 2)*self.cy[:, None]
        f -= zx @ self.by.T
        f -= self.bx @ zy.swapaxes(1, 2)
        return self.qx @ (f*self.inverse) @ self.qy.T


class WoodburySolver:
    """Reuse the 1D bases and keep boundary factors for only the most recent shift."""

    def __init__(self, space: Space) -> None:
        self.axes = parity_axes(space.size)
        if not np.isfinite([space.lx, space.ly]).all() or min(space.lx, space.ly) <= 0:
            raise ValueError('Rectangle lengths must be finite and positive')
        self._m = space.size-2
        sx, sy = 2/space.lx, 2/space.ly
        self._a, self._b, self._inverse_jacobian = sx**2, sy**2, sx*sy
        self._shift: tuple[float, float] | None = None
        self._blocks: tuple[tuple[_Block, ...], ...] = ()
        self.factorizations = 0
        self.solves = 0

    def clear(self) -> None:
        """Release shift-dependent arrays, retaining the bases and counters."""
        self._shift = None
        self._blocks = ()

    def solve(self, rhs: Array, mass: float, viscosity: float) -> Array:
        """Solve the reduced equations for columns of shape ((n-2)^2, nrhs)."""
        if (not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0
                or mass == viscosity == 0):
            raise ValueError('Expected nonnegative finite shifts with at least one positive')
        m = self._m
        rhs = np.asarray(rhs)
        if (rhs.ndim != 2 or rhs.shape[0] != m*m or rhs.dtype.kind not in 'iuf'
                or not np.isfinite(rhs).all()):
            raise ValueError('Expected finite real reduced load columns')
        if not rhs.shape[1]:
            return np.empty(rhs.shape, dtype=float)
        if (mass, viscosity) != self._shift:
            self.clear()
            self._blocks = tuple(tuple(_Block(x, y, self._a, self._b, mass, viscosity)
                                       for y in self.axes) for x in self.axes)
            self._shift = mass, viscosity
            self.factorizations += 1
        loads = np.asarray(rhs.T, dtype=float).reshape(-1, m, m)
        result = np.empty(loads.shape)
        for i, row in enumerate(self._blocks):
            for j, block in enumerate(row):
                part = np.ascontiguousarray(loads[:, i::2, j::2])
                result[:, i::2, j::2] = block.solve(part)
        result *= self._inverse_jacobian
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite Woodbury solution')
        self.solves += 1
        return result.reshape(rhs.shape[1], m*m).T
