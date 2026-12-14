"""Tensor contractions for planar MHD, indexed [x, y] in modes and at nodes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legder, legvander

from .assembly import Array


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


def reconstruct(z: Array, X: Axis, Y: Axis) -> tuple[Array, ...]:
    """Velocity, magnetic field, vorticity and current on the tensor grid."""
    n = X.val.shape[1]
    u, v, a = z.reshape(3, n, n)
    potential = X.val @ a
    omega = X.grad @ v @ Y.val.T - X.val @ u @ Y.grad.T
    current = -X.second @ a @ Y.val.T - potential @ Y.second.T
    return (X.val @ u @ Y.val.T, X.val @ v @ Y.val.T,
            potential @ Y.grad.T, -X.grad @ a @ Y.val.T, omega, current)


def magnetic_divergence(a: Array, X: Axis, Y: Axis) -> Array:
    """Differentiate both component expansions independently, including the highest modes."""
    bx = X.phi @ a @ Y.derivative.T
    by = -X.derivative @ a @ Y.phi.T
    return X.d @ bx + by @ Y.d.T


def weak_load(X: Axis, Y: Axis, w: Array, fx: Array, fy: Array, gx: Array, gy: Array) -> Array:
    return np.stack((X.val.T @ (w*fx) @ Y.val, X.val.T @ (w*fy) @ Y.val,
                     X.val.T @ (w*gx) @ Y.grad - X.grad.T @ (w*gy) @ Y.val)).ravel()


def rotation(X: Axis, Y: Axis, w: Array, fields: tuple[Array, ...]) -> Array:
    """Use one quadrature for Lorentz work and the opposite induction work."""
    u, v, bx, by, omega, j = fields
    emf = w*(u*by-v*bx)
    mx = X.val.T @ (w*(-omega*v+j*by)) @ Y.val
    my = X.val.T @ (w*(omega*u-j*bx)) @ Y.val
    # -(u x B, curl C) with C = curl(phi_i phi_j), curl C = -Delta(phi_i phi_j).
    induction = X.second.T @ emf @ Y.val + X.val.T @ emf @ Y.second
    return np.stack((mx, my, induction)).ravel()
