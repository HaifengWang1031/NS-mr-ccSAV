"""Tensor contractions for planar MHD, indexed [x, y] in modes and at nodes."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from operator import matmul as product

import numpy as np
from numpy.polynomial.legendre import legder, legvander

from .assembly import Array

Contraction = Callable[[Array, Array, Array], Array]


@dataclass(frozen=True)
class Axis:
    polys: Array
    phi: Array
    derivative: Array
    d: Array
    val: Array
    grad: Array
    second: Array

    @classmethod
    def build(cls, n: int, length: float, x: Array) -> Axis:
        phi = np.eye(n+2, n) - np.eye(n+2, n, k=-2)
        d = np.asarray(np.pad(legder(np.eye(n+2), scl=2/length, axis=0), ((0, 1), (0, 0))), dtype=np.float64)
        derivative = d @ phi
        polys = np.asarray(legvander(2*x/length-1, n+1), dtype=np.float64)
        return cls(polys, phi, derivative, d, polys @ phi, polys @ derivative,
                   polys @ (d @ derivative))


def reconstruct(z: Array, X: Axis, Y: Axis, *, curls: bool = True) -> tuple[Array, ...]:
    """Sample u, v, Bx, By. Diagnostics also need vorticity and current."""
    n = X.val.shape[1]
    u, v, a = z.reshape(3, n, n)
    horizontal, potential = X.val @ u, X.val @ a
    fields = (horizontal @ Y.val.T, X.val @ v @ Y.val.T,
              potential @ Y.grad.T, -(X.grad @ a @ Y.val.T))
    if not curls:
        return fields
    omega = X.grad @ v @ Y.val.T - horizontal @ Y.grad.T
    current = -(X.second @ a @ Y.val.T + potential @ Y.second.T)
    return (*fields, omega, current)


def magnetic_divergence(a: Array, X: Axis, Y: Axis, *,
                        matmul: Callable[[Array, Array], Array] = product) -> Array:
    """Differentiate both component expansions independently, including the highest modes."""
    bx = matmul(matmul(X.phi, a), Y.derivative.T)
    by = matmul(matmul(-X.derivative, a), Y.phi.T)
    return matmul(X.d, bx) + matmul(by, Y.d.T)


def weak_load(X: Axis, Y: Axis, w: Array, fx: Array, fy: Array, gx: Array, gy: Array) -> Array:
    return np.stack((X.val.T @ (w*fx) @ Y.val, X.val.T @ (w*fy) @ Y.val,
                     X.val.T @ (w*gx) @ Y.grad - X.grad.T @ (w*gy) @ Y.val)).ravel()


def weighted_fluxes(z: Array, X: Axis, Y: Axis, w: Array,
                    lift: tuple[Array, Array, Array] | None = None,
                    background: float = 0., background_x: float = 0.) -> tuple[Array, Array, Array]:
    """The two independent entries of the traceless stress and the EMF.

    ``background`` is the vertical component and ``background_x`` the horizontal
    component of a uniform imposed field added to the perturbation represented by
    the magnetic potential.  The defaults reproduce the original zero-field model.
    """
    u, v, bx, by = reconstruct(z, X, Y, curls=False)
    if lift is not None:
        u += lift[0]
        v += lift[1]
    bx += background_x
    # Remove the constant vertical background stress before squaring the total
    # field.  Its divergence is zero and its traction against a tangential lid
    # vanishes.  A horizontal background contributes a constant to `normal` whose
    # gradient is zero, so it may be kept in the total-field expression.
    normal = .5*w*(u*u-v*v-bx*bx+by*(by+2*background))
    by += background
    return normal, w*(u*v-bx*by), w*(u*by-v*bx)


def _contract(x: Array, field: Array, y: Array) -> Array:
    return x.T @ field @ y


def induction_load(X: Axis, Y: Axis, emf: Array, *, contract: Contraction = _contract) -> Array:
    """Test weighted EMF against Delta(phi_i phi_j), retaining the natural E_z condition."""
    return contract(X.second, emf, Y.val) + contract(X.val, emf, Y.second)


def project_fluxes(X: Axis, Y: Axis, normal: Array, shear: Array, emf: Array, *,
                   contract: Contraction = _contract) -> Array:
    """For solenoidal U and B, div(T) equals the full rotational momentum force.

    T = U⊗U − B⊗B − (|U|² − |B|²)I/2. Keeping its isotropic correction
    preserves the pressure gradient on all homogeneous vector test functions.
    """
    mx = -(contract(X.grad, normal, Y.val) + contract(X.val, shear, Y.grad))
    my = contract(X.val, normal, Y.grad) - contract(X.grad, shear, Y.val)
    return np.stack((mx, my, induction_load(X, Y, emf, contract=contract))).ravel()
