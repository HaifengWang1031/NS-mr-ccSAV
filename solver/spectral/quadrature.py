"""Model-owned, bounded quadrature plans; public Space sampling stays uncached."""
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numba import njit
from scipy.linalg import cho_solve_banded

from . import basis
from .assembly import Array, Space
from .mass import TensorMass


_MODAL_DIVERGENCE_MIN_SIZE = 512
_SYMMETRIC_CONVECTION_MIN_SIZE = 512


def _positive_nodes(matrix: Array) -> tuple[Array, Array]:
    """Pack even and odd modes on the nonnegative half of a symmetric Gauss grid."""
    midpoint = matrix.shape[1]//2
    return (np.ascontiguousarray(matrix[::2, midpoint:]),
            np.ascontiguousarray(matrix[1::2, midpoint:]))


@njit(cache=True)
def _unfold(even: Array, odd: Array, half: int, sign: int) -> Array:
    q = even.shape[1]+half
    out = np.empty((even.shape[0], q))
    for i in range(even.shape[0]):
        for j in range(even.shape[1]):
            a, b = even[i, j], odd[i, j]
            out[i, half+j] = a+b
            mirror = q-1-(half+j)
            if mirror < half:
                out[i, mirror] = sign*(a-b)
    return out


@njit(cache=True)
def _fold(values: Array) -> tuple[Array, Array]:
    rows, q = values.shape
    half, center = q//2, q%2
    even, odd = np.empty((rows, half+center)), np.empty((rows, half))
    for i in range(rows):
        if center:
            even[i, 0] = values[i, half]
        for j in range(half):
            left, right = values[i, half-1-j], values[i, half+center+j]
            even[i, center+j] = right+left
            odd[i, j] = right-left
    return even, odd


class _SymmetricAxis:
    def __init__(self, values: Array, derivatives: Array) -> None:
        self.half = values.shape[1]//2
        self.values = _positive_nodes(values)
        self.derivatives = _positive_nodes(derivatives)

    def value(self, coefficients: Array) -> Array:
        even, odd = self.values
        return _unfold(coefficients[:, ::2] @ even, coefficients[:, 1::2] @ odd, self.half, 1)

    def sample(self, coefficients: Array) -> tuple[Array, Array]:
        even = np.ascontiguousarray(coefficients[:, ::2])
        odd = np.ascontiguousarray(coefficients[:, 1::2])
        return (_unfold(even @ self.values[0], odd @ self.values[1], self.half, 1),
                _unfold(even @ self.derivatives[0], odd @ self.derivatives[1], self.half, -1))


def _folded_projection(values: Array, weights: tuple[Array, Array], *, derivative: bool) -> Array:
    even, odd = _fold(values)
    # Derivatives reverse reflection parity. Only the even fold includes the center.
    if derivative:
        pe, po = odd @ weights[0][:, -odd.shape[1]:].T, even @ weights[1].T
    else:
        pe, po = even @ weights[0].T, odd @ weights[1][:, -odd.shape[1]:].T
    out = np.empty((values.shape[0], pe.shape[1]+po.shape[1]))
    out[:, ::2], out[:, 1::2] = pe, po
    return out


@njit(cache=True)
def _divergence_coefficients(u: Array, v: Array, sx: Array, sy: Array) -> Array:
    """Convert d_x u + d_y v to a single plain-Legendre coefficient table."""
    n = sx.size
    out = np.zeros((n+2, n+2))
    for i in range(n):
        for j in range(n):
            dx = sx[i]*u[i, j]
            dy = sy[j]*v[i, j]
            out[i+1, j] += dx
            out[i+1, j+2] -= dx
            out[i, j+1] += dy
            out[i+2, j+1] -= dy
    return out


@dataclass(frozen=True)
class QuadraturePlan:
    x: Array
    y: Array
    weight: Array
    values_x: Array
    values_y: Array
    derivative_x: Array
    derivative_y: Array
    pressure_x: Array
    pressure_y: Array
    weighted_x: Array
    weighted_y: Array
    modal_divergence: tuple[Array, Array, Array, Array] | None = None
    _geometry: tuple[Space, Array, Array] | None = None

    @classmethod
    def build(cls, space: Space, extra: int) -> "QuadraturePlan":
        x, wx, y, wy = space.nodes(extra=extra)
        vx, vy = space.velocity_values(x, y)
        dx, dy = space.velocity_derivatives(x, y)
        n = space.size
        modal = None
        if n >= _MODAL_DIVERGENCE_MIN_SIZE:
            lx = basis.legendre_values(n+1, 2*x/space.lx-1)
            ly = basis.legendre_values(n+1, 2*y/space.ly-1)
            scale = -(2*np.arange(n, dtype=np.float64)+3)
            modal = lx, ly, scale*(2/space.lx), scale*(2/space.ly)
            for array in modal:
                array.flags.writeable = False
            px, py = lx[:n], ly[:n]
        else:
            px, py = space.pressure_values(x, y)
        arrays = (x, y, np.outer(wy, wx), vx, vy, dx, dy, px, py,
                  vx * wx[None, :], vy * wy[None, :])
        for array in arrays:
            array.flags.writeable = False
        wx.flags.writeable = wy.flags.writeable = False
        return cls(*arrays, modal_divergence=modal, _geometry=(space, wx, wy))

    def evaluate(self, coefficients: Array) -> Array:
        return self.values_y.T @ coefficients.T @ self.values_x

    def convection_values(self, coefficients: Array) -> Array:
        """Sample only the field, retaining both halves of the Gauss grid."""
        if not self._symmetric_convection:
            return self.evaluate(coefficients)
        x, y = self._symmetric_axes
        return x.value(y.value(coefficients).T)

    def sample(self, coefficients: Array) -> tuple[Array, Array, Array]:
        """Value and both derivatives, sharing the first tensor contraction."""
        left = self.values_y.T @ coefficients.T
        derivative_left = self.derivative_y.T @ coefficients.T
        return left @ self.values_x, left @ self.derivative_x, derivative_left @ self.values_x

    @cached_property
    def _symmetric_axes(self) -> tuple[_SymmetricAxis, _SymmetricAxis]:
        return (_SymmetricAxis(self.values_x, self.derivative_x),
                _SymmetricAxis(self.values_y, self.derivative_y))

    @property
    def _symmetric_convection(self) -> bool:
        return self.values_x.shape[0] >= _SYMMETRIC_CONVECTION_MIN_SIZE

    def _convection_sample(self, coefficients: Array) -> tuple[Array, Array, Array]:
        if not self._symmetric_convection:
            return self.sample(coefficients)
        x, y = self._symmetric_axes
        left, dy_left = y.sample(coefficients)
        values, dx = x.sample(left.T)
        return values, dx, x.value(dy_left.T)

    @cached_property
    def _riesz_mass(self) -> TensorMass:
        assert self._geometry is not None
        return TensorMass(self._geometry[0])

    def _axis_projector(self, weights: Array, *, derivative: bool = False) -> Callable[[Array], Array]:
        if self._symmetric_convection:
            half = _positive_nodes(weights)
            return lambda values: _folded_projection(values, half, derivative=derivative)
        return lambda values: values @ weights.T

    @cached_property
    def _riesz_axes(self) -> tuple[Callable[[Array], Array], Callable[[Array], Array]]:
        factors = self._riesz_mass
        # Push the two exact 1D mass inverses into the reusable projection weights.
        x = cho_solve_banded((factors.x, True), self.weighted_x)
        y = cho_solve_banded((factors.y, True), self.weighted_y)
        return self._axis_projector(x), self._axis_projector(y)

    @cached_property
    def _riesz_derivative_axes(self) -> tuple[Callable[[Array], Array], Callable[[Array], Array]]:
        assert self._geometry is not None
        _, wx, wy = self._geometry
        factors = self._riesz_mass
        dx = cho_solve_banded((factors.x, True), self.derivative_x*wx)
        dy = cho_solve_banded((factors.y, True), self.derivative_y*wy)
        return self._axis_projector(dx, derivative=True), self._axis_projector(dy, derivative=True)

    def _riesz_project(self, values: Array) -> Array:
        x, y = self._riesz_axes
        return y(x(values).T)

    def flux_divergence(self, flux_x: Array, flux_y: Array) -> Array:
        """Riesz coefficients of div(flux) against zero-trace velocity tests."""
        x, y = self._riesz_axes
        dx, dy = self._riesz_derivative_axes
        result = y(dx(flux_x).T)
        result += dy(x(flux_y).T)
        return -result

    def _riesz_skew(self, advection: Array, flux_x: Array, flux_y: Array) -> Array:
        """Factor the same discrete weak skew form and apply its mass inverse."""
        x, y = self._riesz_axes
        dx, dy = self._riesz_derivative_axes
        first = x(advection)
        first -= dx(flux_x)
        result = y(first.T)
        result -= dy(x(flux_y).T)
        result *= .5
        return result

    def project(self, values: Array) -> Array:
        return self.weighted_x @ values.T @ self.weighted_y.T

    def stiffness_load(self, flux_x: Array, flux_y: Array) -> Array:
        first = self.values_y @ (flux_x * self.weight) @ self.derivative_x.T
        second = self.derivative_y @ (flux_y * self.weight) @ self.values_x.T
        return first.T + second.T

    def divergence(self, u: Array, v: Array) -> Array:
        if self.modal_divergence is not None and u.dtype == v.dtype == np.float64:
            lx, ly, sx, sy = self.modal_divergence
            if u.shape == v.shape == (sx.size, sy.size):
                coefficients = _divergence_coefficients(u, v, sx, sy)
                return ly.T @ coefficients.T @ lx
        return (self.values_y.T @ u.T @ self.derivative_x
                + self.derivative_y.T @ v.T @ self.values_x)


class QuadratureCache:
    """One immutable Space per cache; only a few quadrature resolutions are retained."""

    def __init__(self, space: Space, capacity: int = 4) -> None:
        self.space = space
        self.capacity = capacity
        self.plans: OrderedDict[int, QuadraturePlan] = OrderedDict()

    def get(self, extra: int) -> QuadraturePlan:
        if extra not in self.plans:
            plan = QuadraturePlan.build(self.space, extra)
            if len(self.plans) >= self.capacity:
                self.plans.popitem(last=False)
            self.plans[extra] = plan
        self.plans.move_to_end(extra)
        return self.plans[extra]

    def clear(self) -> None:
        self.plans.clear()
