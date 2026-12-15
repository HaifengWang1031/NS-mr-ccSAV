"""Generalized eigenmodes for the velocity and the magnetic curl space."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd

from ..column_checks import ColumnChecks
from .space import Array, ChannelSpace, derivative


def _energy_modes(mass: Array, weighted_curl: Array, driver: str) -> tuple[Array, Array]:
    """Whiten M=R.T@R and factor the weighted curl without squaring its condition number."""
    R = cholesky(mass)
    whitened = solve_triangular(R, weighted_curl.T, trans='T').T
    _, singular, vh = svd(whitened, full_matrices=False, lapack_driver=driver)
    V = solve_triangular(R, vh[::-1].T)
    V *= np.sign(V[np.argmax(abs(V), axis=0), np.arange(len(V))])
    lam = singular[::-1]**2
    if lam[0] <= 0.:
        raise ArithmeticError('Nonpositive channel diffusion eigenvalue')
    return lam, V


def _parity_rows(parity: int, mean_flow: bool) -> tuple[slice, slice, slice]:
    """Legendre degrees of the axial, potential and curl maps for a Shen block."""
    same, opposite = slice(parity, None, 2), slice(1-parity, None, 2)
    # Only the mean flow uses axial velocity itself as the primary polynomial.
    return (same, same, opposite) if mean_flow else (opposite, same, same)


def _parity_blocks(raw: tuple[Array, Array, Array], wave: float, norm: Array,
                   weight: float, mean_flow: bool
                   ) -> Iterator[tuple[tuple[Array, Array, Array], Array, Array]]:
    """Yield the raw maps, rates and normalized Shen vectors of each parity."""
    for parity in (0, 1):
        axial, same, curl = _parity_rows(parity, mean_flow)
        u, p, j = (np.ascontiguousarray(a[rows, same])
                   for a, rows in zip(raw, (axial, same, curl)))
        transverse = wave*p
        mass = (u.T*norm[axial])@u+(transverse.T*norm[same])@transverse
        lam, V = _energy_modes(mass, np.sqrt(norm[curl])[:, None]*j, 'gesdd')
        V /= np.sqrt(weight)
        yield (u, p, j), lam, V


def _parity_modes(raw: tuple[Array, Array, Array], wave: float, norm: Array,
                  weight: float, mean_flow: bool, maps: Array, values: Array,
                  shen: Array, magnetic: bool) -> None:
    """Diagonalize both parity blocks, then merge their eigenmodes in frequency order."""
    maps.fill(0.)
    shen.fill(0.)
    factors = _parity_blocks(raw, wave, norm, weight, mean_flow)
    for parity, ((u, p, j), lam, V) in enumerate(factors):
        axial, same, curl = _parity_rows(parity, mean_flow)
        values[same] = lam
        maps[0, same, axial] = (u@V).T
        maps[1, same, same] = (p@V).T
        maps[2, same, curl] = (j@V).T
        # Independently project onto b_j=P_j-P_{j+2}. Clamped velocity
        # potentials use b_j/(2j+3) - b_{j+2}/(2j+7).
        block = shen[same, same]
        if magnetic:
            block[:, :-1] = V.T
        elif not mean_flow:
            block[:, :-1] = V.T
            block[:, 1:] -= V.T
            block /= 2*np.arange(shen.shape[1])[same]+3
    order = np.argsort(values, kind='stable')
    values[:] = values[order]
    maps[:] = maps[:, order]
    shen[:] = shen[order]


@dataclass(frozen=True)
class Modes:
    # All maps have layout [field, Fourier row, input mode, Legendre degree].
    axial: Array
    potential: Array
    curl: Array
    eigenvalues: Array
    # Only one copy of each positive wave, with the mean at index zero.
    shen: Array | None = None

    @classmethod
    def build(cls, space: ChannelSpace, weight: float) -> Modes:
        """Normalize for the integral of |velocity|² + weight*|magnetic perturbation|²."""
        maps = np.empty((3, *space.shape, space.n+4))
        values = np.empty(space.shape)
        shen = (np.empty((2, space.kmax+1, space.n, space.n+2))
                if space.n >= 128 else None)
        norm = 2./(2*np.arange(space.n+4)+1)
        for field in range(2):
            for k in range(space.kmax+1):
                u, p, curl = space.raw(bool(field), k)
                if shen is not None:
                    _parity_modes((u, p, curl), k*space.kappa, norm, weight if field else 1.,
                                  field == 0 and k == 0, maps[:, field, k], values[field, k],
                                  shen[field, k], bool(field))
                    continue
                transverse = k*space.kappa*p
                mass = (u.T*norm)@u+(transverse.T*norm)@transverse
                lam, V = _energy_modes(mass, np.sqrt(norm)[:, None]*curl, 'gesvd')
                if field:
                    V /= np.sqrt(weight)
                maps[:, field, k] = (np.stack((u, p, curl))@V).transpose(0, 2, 1)
                values[field, k] = lam
        # Positive and negative phases share a single factorization.
        s = space.kmax+1
        maps[:, :, s:] = maps[:, :, 1:s]
        values[:, s:] = values[:, 1:s]
        return cls(maps[0], maps[1], maps[2], values, shen)


def apply_rows(vector: Any, maps: Any) -> Any:
    """Apply independent row maps to one vector or a leading batch."""
    return (vector[..., None, :]@maps)[..., 0, :]


class Diagonal:
    """Pure modal shifts, full polynomial and physical divergence checks per RHS."""

    def _setup_grid(self, space: ChannelSpace, eigenvalues: Array, ratio: float, xp: Any) -> None:
        self.xp, self.shape = xp, space.shape
        self.size = int(np.prod(space.shape))
        self.X = xp.asarray(space.fourier(space.x))
        self.Z = xp.asarray(np.polynomial.legendre.legvander(space.quadrature[0], space.n+3))
        self.partner = xp.asarray(space.partner)
        self.wave = xp.asarray(space.signed[:, None])
        self.rates = xp.asarray((eigenvalues*np.array([1., ratio])[:, None, None]).ravel())

    def __init__(self, space: ChannelSpace, modes: Modes, ratio: float, xp: Any = np) -> None:
        self._setup_grid(space, modes.eigenvalues, ratio, xp)
        self.axial = xp.asarray(modes.axial)
        self.mean_axial = self.axial[0, 0, :, 0]
        # Form transverse coefficients first. Differentiate those coefficients
        # separately from the x derivative of the axial field in every solve.
        self.shen = modes.shen is not None
        if modes.shen is None:
            transverse = modes.potential[:, space.partner]*space.signed[None, :, None, None]
            self.dz = xp.asarray(derivative(np.eye(space.n+4)).T)
        else:
            # Keep the wall factors through synthesis and differentiation.
            # b'_j = -(2j+3)P_{j+1}, including the highest retained mode.
            transverse = np.empty((*space.shape, space.n+2))
            s = space.kmax+1
            np.multiply(modes.shen, space.signed[None, :s, None, None], out=transverse[:, :s])
            np.negative(transverse[:, 1:s], out=transverse[:, s:])
            self.dz = xp.asarray(-(2.*np.arange(space.n+2)+3))
        transverse[0] *= -1
        self.transverse = xp.asarray(transverse)

    def normal_basis(self, polynomials: Any) -> Any:
        """Evaluate the same normal-field basis used for the divergence check."""
        if self.shen:
            return polynomials[..., :-2]-polynomials[..., 2:]
        return polynomials

    def matmul(self, left: Any, right: Any) -> Any:
        """Dense contractions, overridable by a capture-safe CUDA implementation."""
        return left@right

    def rows(self, vector: Any, maps: Any) -> Any:
        return self.matmul(vector[..., None, :], maps)[..., 0, :]

    def divergence(self, vectors: Any) -> tuple[Any, Any]:
        q = vectors.reshape(-1, *self.shape)
        paired = q[:, :, self.partner, :]
        dx = self.wave*self.rows(q, self.axial)[:, :, self.partner, :]
        normal = self.rows(paired, self.transverse)
        if self.shen:
            dz = self.xp.zeros_like(dx)
            dz[..., 1:-1] = normal*self.dz
        else:
            dz = self.matmul(normal, self.dz)
        coefficients = dx+dz
        return coefficients, self.matmul(self.matmul(self.X, coefficients), self.Z.T)

    def checks(self, vectors: Any) -> tuple[Any, Any]:
        modal, physical = self.divergence(vectors)
        return (self.xp.abs(modal).max(axis=(-2, -1)), self.xp.abs(physical).max(axis=(-2, -1)))

    def solve(self, rhs: Any, mass: float, viscosity: float, tol: float) -> tuple[Any, Any]:
        """Preserve the public array layout for callers that consume packed rows."""
        fields, checks = self.solve_checked(rhs, mass, viscosity, tol)
        return fields, checks.rows(self.xp)

    def solve_checked(self, rhs: Any, mass: float, viscosity: float, tol: float) -> tuple[Any, ColumnChecks]:
        """Keep per-RHS metrics as arrays until a host transfer actually needs rows."""
        xp = self.xp
        denominator = mass+viscosity*self.rates
        fields = rhs/denominator
        defect = mass*fields+viscosity*(fields*self.rates)-rhs
        residual = xp.abs(defect).max(axis=1)/(1+xp.abs(rhs).max(axis=1))
        modal, physical = self.checks(fields)
        constraint = xp.maximum(modal, physical).max(axis=1)
        valid = (xp.isfinite(fields).all(axis=1) & (residual <= tol)
                 & (constraint <= tol*(1+xp.abs(fields).max(axis=1))))
        return fields, ColumnChecks(residual, constraint, valid, physical.max(axis=1))
