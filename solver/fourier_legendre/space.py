"""One streamwise period, wall-normal coordinate z in [-1,1].

Real Fourier rows are mean, cos(1..K), sin(1..K), orthonormal in dx.
Each nonzero velocity mode is the curl of a clamped stream function.
The mean flow is a free Dirichlet profile, so a pressure drop can drive flux.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
from numpy.polynomial.legendre import legder
from numpy.typing import NDArray
from scipy.special import roots_legendre

Array = NDArray[np.float64]


class Fields(NamedTuple):
    u: Array
    w: Array
    bx: Array
    bz: Array
    omega: Array
    j: Array


def derivative(poly: Array) -> Array:
    """Differentiate columns in ordinary Legendre coordinates, preserving degree slots."""
    return np.pad(legder(poly, axis=0), ((0, 1), (0, 0)))


def wall_basis(n: int, *, clamped: bool) -> Array:
    """Shen differences and their integrals, padded to the common degree n+3."""
    p = np.eye(n+4, n+2)-np.eye(n+4, n+2, k=-2)
    if not clamped:
        return p[:, :n]
    d = 2*np.arange(n)+3
    return p[:, :n]/d - p[:, 2:]/(d+4)


@dataclass(frozen=True)
class ChannelSpace:
    kmax: int
    n: int
    kappa: float = 1.

    def __post_init__(self) -> None:
        if (type(self.kmax) is not int or self.kmax < 1 or type(self.n) is not int or self.n < 2
                or not np.isfinite(self.kappa) or self.kappa <= 0):
            raise ValueError('Require kmax >= 1, n >= 2 and positive finite kappa')

    @property
    def length(self) -> float:
        return 2*np.pi/self.kappa

    @property
    def shape(self) -> tuple[int, int, int]:
        return 2, 2*self.kmax+1, self.n

    @cached_property
    def x(self) -> Array:
        # Strictly more than 3K prevents aliasing of retained quadratic products.
        nx = 3*self.kmax+1
        return self.length*np.arange(nx)/nx

    @cached_property
    def quadrature(self) -> tuple[Array, Array]:
        # Integrate triple polynomials exactly and oversample the analytic lift.
        z, w = roots_legendre(max(24, (3*(self.n+3)+2)//2+4))
        return z, w

    @cached_property
    def partner(self) -> NDArray[np.int64]:
        k = np.arange(1, self.kmax+1)
        return np.r_[0, k+self.kmax, k]

    @cached_property
    def signed(self) -> Array:
        k = self.kappa*np.arange(1, self.kmax+1)
        return np.r_[0., k, -k]

    def fourier(self, x: Array) -> Array:
        theta = np.outer(x, self.signed[1:self.kmax+1])
        return np.column_stack((np.ones(len(x)), np.sqrt(2)*np.cos(theta),
                                np.sqrt(2)*np.sin(theta)))/np.sqrt(self.length)

    def background(self, x: Array, z: Array, amplitude: float) -> tuple[Array, Array, Array]:
        """Harmonic a_L and B=(-a_z,a_x), evaluated without cosh overflow."""
        k = self.kappa
        pos, neg = np.exp(k*(z-1)), np.exp(-k*(z+1))
        ratio = amplitude/(1+np.exp(-2*k))
        sin = ratio*np.sin(k*x[:, None])
        return sin*(pos+neg)/k, -sin*(pos-neg), ratio*np.cos(k*x[:, None])*(pos+neg)

    def raw(self, magnetic: bool, k: int) -> tuple[Array, Array, Array]:
        """Wall maps for axial field, potential and curl, before normalization.

        The magnetic axial component uses the opposite sign. The transverse
        component is obtained from the potential by a Fourier derivative.
        """
        mean = not magnetic and k == 0
        p = wall_basis(self.n, clamped=not (mean or magnetic))
        if mean:
            return p, np.zeros_like(p), -derivative(p)
        if not magnetic and self.n >= 128:
            # The clamped basis has derivative P_{j+3}-P_{j+1}. Expanding
            # before differentiating injects roundoff into every lower row.
            dz = np.eye(self.n+4, self.n, k=-3)-np.eye(self.n+4, self.n, k=-1)
            dzz = np.eye(self.n+4, self.n, k=-2)*(2*np.arange(self.n)+5)
            return dz, p, (self.kappa*k)**2*p-dzz
        dz = derivative(p)
        return (-dz if magnetic else dz), p, (self.kappa*k)**2*p-derivative(dz)
