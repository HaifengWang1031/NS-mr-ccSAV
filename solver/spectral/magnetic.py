"""Shifted magnetic diffusion in a tensor Legendre curl space.

The field is (a_y, -a_x), where the potential a uses phi_i = P_i - P_{i+2}.
The mass and diffusion forms are (grad a, grad c) and (Delta a, Delta c).
Both actions and the inverse use only one-dimensional matrices and boundary
factors, with O(n^2) storage for a fixed number of right-hand sides.
"""
from numbers import Real
from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from .basis import Array, mass_reference, stiffness_reference


def _finite(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and bool(np.isfinite(value))


class _Modes(NamedTuple):
    q: Array
    eigenvalues: Array
    trace: Array


class _Axis:
    """Physical Gram matrices of phi, phi' and phi'', and the two parity bases."""

    def __init__(self, n: int, length: float) -> None:
        scale = 2/length
        self.g = mass_reference(n)/scale
        self.s = stiffness_reference(n)*scale
        # phi_i'' = -(2i+3) P'_{i+1} on the reference interval.
        i = np.arange(n, dtype=float)
        k = np.minimum.outer(i, i)
        self.h = (scale**3 * np.outer(2*i+3, 2*i+3) * (k+1)*(k+2)
                  * (np.add.outer(i, i) % 2 == 0))
        self.blocks = tuple(self._modes(n, scale, p) for p in range(min(2, n)))

    def _modes(self, n: int, scale: float, p: int) -> _Modes:
        """Diagonalize S relative to G and represent H-S G^-1 S by one vector.

        On one parity of polynomials up to degree n+1, span(phi_i) is the
        kernel of evaluation at +1. The L2 Riesz representative of this trace
        has squared norm c. Projecting phi_i'' onto the span gives Gram
        S G^-1 S by parts. The remainder has Gram t t^T / c on [-1,1].
        """
        i = np.arange(p, n, 2, dtype=float)
        degrees = np.arange(p, n+2, 2)
        c = np.sum(2*degrees+1)/2
        t = -(2*i+3)*(i+1)*(i+2)/2
        # Invert the pencil to resolve the small eigenvalues of S well.
        mu, v = eigh(self.g[p::2, p::2], self.s[p::2, p::2])
        q = v/np.sqrt(mu)
        return _Modes(q, 1/mu, (q.T @ t)*np.sqrt(scale**3/c))


class _Block:
    """One parity pair: D + U U^T with U=[b_x tensor I, I tensor b_y]."""

    def __init__(self, x: _Modes, y: _Modes, mass: float, viscosity: float) -> None:
        self.qx, self.qy = x.q, y.q
        d = x.eigenvalues[:, None] + y.eigenvalues
        self.inverse = 1/(d*(mass + viscosity*d))
        if not np.isfinite(self.inverse).all() or np.any(self.inverse <= 0):
            raise FloatingPointError('Invalid shifted magnetic diagonal')
        self.factor: tuple[Array, bool] | None = None
        if viscosity == 0:
            return
        self.bx = np.sqrt(viscosity)*x.trace
        self.by = np.sqrt(viscosity)*y.trace
        # I+U^T D^-1 U has diagonal within-axis blocks and one dense cross block.
        yy = np.diag(1 + self.bx**2 @ self.inverse)
        xx = np.diag(1 + self.inverse @ (self.by**2))
        xy = self.inverse*np.outer(self.bx, self.by)
        self.factor = cho_factor(np.block([[yy, xy.T], [xy, xx]]))

    def solve(self, loads: Array) -> Array:
        """Apply the Woodbury inverse in (load, x, y) order."""
        f = self.qx.T @ loads @ self.qy
        scaled = f*self.inverse
        if self.factor is not None:
            edges = np.concatenate((self.bx @ scaled, scaled @ self.by), axis=1)
            z = cho_solve(self.factor, edges.T, check_finite=False).T
            ny = self.by.size
            correction = (self.bx[:, None]*z[:, None, :ny]
                          + z[:, ny:, None]*self.by)
            scaled = (f-correction)*self.inverse
        return self.qx @ scaled @ self.qy.T


class MagneticSolver:
    """Map weak load columns to potential coefficients packed in C order [x,y]."""

    def __init__(self, n: int, lx: float, ly: float, *, tolerance: float = 1e-10) -> None:
        if type(n) is not int or n < 1:
            raise ValueError('Expected a positive integer number of magnetic modes')
        if not all(_finite(v) and v > 0 for v in (lx, ly, tolerance)):
            raise ValueError('Rectangle lengths and tolerance must be finite and positive')
        self.n = n
        self.tolerance = tolerance
        self.x, self.y = _Axis(n, lx), _Axis(n, ly)
        self._shift: tuple[float, float] | None = None
        self._blocks: tuple[tuple[_Block, ...], ...] = ()
        self.factorizations = 0
        self.solves = 0

    def clear(self) -> None:
        """Discard the current shift, retaining the one-dimensional bases and counters."""
        self._shift = None
        self._blocks = ()

    def _matrices(self, vector: Array) -> Array:
        if vector.ndim not in (1, 2) or vector.shape[0] != self.n**2 or vector.dtype.kind not in 'iuf':
            raise ValueError('Expected a real magnetic vector or columns with n*n rows')
        return vector.T.reshape(-1, self.n, self.n)

    def apply_mass(self, vector: Array) -> Array:
        """Apply the gradient Gram to a packed potential or batch of columns."""
        a = self._matrices(vector)
        x, y = self.x, self.y
        return (x.s @ a @ y.g + x.g @ a @ y.s).reshape(vector.T.shape).T

    def apply_stiffness(self, vector: Array) -> Array:
        """Apply the Laplacian Gram to a packed potential or batch of columns."""
        a = self._matrices(vector)
        x, y = self.x, self.y
        return (x.h @ a @ y.g + 2*x.s @ a @ y.s + x.g @ a @ y.h).reshape(vector.T.shape).T

    def _backsolve(self, rhs: Array) -> Array:
        loads = rhs.T.reshape(-1, self.n, self.n)
        result = np.empty(loads.shape)
        for p, row in enumerate(self._blocks):
            for q, block in enumerate(row):
                part = np.ascontiguousarray(loads[:, p::2, q::2])
                result[:, p::2, q::2] = block.solve(part)
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite magnetic response')
        self.solves += 1
        return result.reshape(rhs.T.shape).T

    def solve(self, rhs: Array, mass: float, viscosity: float) -> Array:
        """Solve (mass*M + viscosity*K)X = rhs for columns of shape (n*n, nrhs)."""
        return self.solve_checked(rhs, mass, viscosity)[0]

    def solve_checked(self, rhs: Array, mass: float, viscosity: float) -> tuple[Array, Array]:
        """Return potential columns and their scaled residuals in the original forms."""
        if not all(_finite(v) and v >= 0 for v in (mass, viscosity)) or mass == viscosity == 0:
            raise ValueError('Expected finite nonnegative shifts, at least one positive')
        rhs = np.asarray(rhs)
        if rhs.ndim != 2 or rhs.shape[0] != self.n**2 or rhs.dtype.kind not in 'iuf':
            raise ValueError('Expected real magnetic load columns with n*n rows')
        rhs = np.asarray(rhs, dtype=float)
        if not np.isfinite(rhs).all():
            raise ValueError('Magnetic loads must be finite')
        if not rhs.shape[1]:
            return np.empty_like(rhs), np.empty(0)
        if self._shift != (mass, viscosity):
            self.clear()
            self._blocks = tuple(tuple(_Block(x, y, mass, viscosity) for y in self.y.blocks)
                                 for x in self.x.blocks)
            self._shift = mass, viscosity
            self.factorizations += 1

        def defect(a: Array) -> Array:
            if viscosity == 0:
                return mass*self.apply_mass(a) - rhs
            if mass == 0:
                return viscosity*self.apply_stiffness(a) - rhs
            return mass*self.apply_mass(a) + viscosity*self.apply_stiffness(a) - rhs

        # One defect correction using the same factors limits high-mode roundoff.
        a = self._backsolve(rhs)
        a -= self._backsolve(defect(a))
        residual = np.max(np.abs(defect(a)), axis=0)/(1 + np.max(np.abs(rhs), axis=0))
        for j, error in enumerate(residual):
            if not np.isfinite(error) or error > self.tolerance:
                raise RuntimeError(f'Magnetic column {j}: residual={error:.3e}')
        return a, residual
