"""Smooth moving lid and imposed vertical flux for planar Legendre MHD.

The laboratory-frame tangential electric field vanishes in the weak form.
The moving top therefore has eta*j = g*B0, not a homogeneous current trace.
Only the deviations from the stationary lifts are stored in the state.
"""
from collections.abc import Callable

import numpy as np

from ._mhd_fields import Axis, induction_load, project_fluxes, weighted_fluxes
from .assembly import Array, Space
from .mhd import LegendreMHD, LegendreMHDState, _WeakLoads
from .solenoidal import _finite
from .solenoidal_lifting import SolenoidalLid


def lid_fields(lid: SolenoidalLid, x: Array, y: Array) -> tuple[Array, Array, Array]:
    """Stationary velocity and vorticity in the MHD grid's [x, y] convention."""
    u, v = lid.velocity(x, y)
    _, uy, vx, _ = lid.derivatives(x, y)
    return u.T, v.T, (vx-uy).T


def lid_diffusion(lid: SolenoidalLid, nu: float) -> Array:
    kx, ky, _ = lid.loads()
    return nu*np.concatenate((kx.ravel(), ky.ravel(), np.zeros(lid.space.velocity_dofs)))


def total_fields(fields: tuple[Array, ...], lift: tuple[Array, Array, Array],
                 vertical_field: float) -> tuple[Array, ...]:
    u, v, bx, by, omega, j = fields
    return u+lift[0], v+lift[1], bx, by+vertical_field, omega+lift[2], j


def lid_strain(lid: SolenoidalLid, x: Array, y: Array) -> tuple[Array, Array]:
    """Factors pairing the weighted stress entries with minus the lift gradient."""
    ux, uy, vx, vy = lid.derivatives(x, y)
    return np.ascontiguousarray((vy-ux).T), np.ascontiguousarray(-(uy+vx).T)


def magnetic_traction(X: Axis, Y: Axis, weight: Array, horizontal: Array,
                      normal: Array, shear: Array, background: float) -> Array:
    """Coefficients of the top-wall work −B0 ∫ g Bx in the magnetic potential.

    The uniform field contributes B0 (j, horizontal) in rotational form.
    Subtract its volume stress work to obtain the boundary term with exactly
    the same Gauss rule as induction, including for high-order modes.
    """
    current = -induction_load(X, Y, weight*horizontal)
    volume = -(X.grad.T @ (weight*normal) @ Y.val + X.val.T @ (weight*shear) @ Y.grad)
    return (background*(current-volume)).ravel()


class _LidLoads(_WeakLoads):
    """The stationary lift contributes a known viscous load in every stage."""
    model: 'LegendreMHDLid'

    def force(self, t: float) -> Array:
        return super().force(t) - self.model._lid_diffusion


class LegendreMHDLid(LegendreMHD):
    """Fixed smooth top velocity, uniform vertical background and zero normal perturbation."""

    def __init__(self, space: Space, nu: float, eta: float, *, vertical_field: float,
                 lid: SolenoidalLid | None = None, force: Callable[[float], Array] | None = None,
                 linear_solver: str = 'direct', tolerance: float = 1.e-10) -> None:
        if not _finite(vertical_field):
            raise ValueError('Expected a finite vertical magnetic field')
        if lid is None:
            lid = SolenoidalLid(space)
        if not isinstance(lid, SolenoidalLid) or lid.space != space:
            raise ValueError('Expected a SolenoidalLid on the same space')
        super().__init__(space, nu, eta, force=force, linear_solver=linear_solver, tolerance=tolerance)
        self.lid, self.vertical_field = lid, float(vertical_field)
        self._lift = lid_fields(lid, self.x[:, 0], self.y[0, :])
        self._strain = lid_strain(lid, self.x[:, 0], self.y[0, :])
        self._traction = magnetic_traction(self.X, self.Y, self.weight, self._lift[0],
                                           *self._strain, self.vertical_field)
        self._lid_diffusion = lid_diffusion(lid, nu)

    def stage_momentum(self) -> _LidLoads:
        return _LidLoads(self)

    def sample(self, z: Array) -> tuple[Array, ...]:
        return total_fields(super().sample(z), self._lift, self.vertical_field)

    def evaluate(self, state: LegendreMHDState, x: Array, y: Array) -> tuple[Array, ...]:
        return total_fields(super().evaluate(state, x, y), lid_fields(self.lid, x, y), self.vertical_field)

    def project(self, ux: Array | float, uy: Array | float, bx: Array | float, by: Array | float) -> Array:
        """Project physical totals after removing the fixed wall and background field."""
        return super().project(ux-self._lift[0], uy-self._lift[1], bx, by-self.vertical_field)

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        normal, shear, emf = weighted_fluxes(velocity, self.X, self.Y, self.weight,
                                             self._lift, self.vertical_field)
        volume = np.sum(normal*self._strain[0] + shear*self._strain[1])
        wall = self._traction @ velocity[2*self.modes:]
        return project_fluxes(self.X, self.Y, normal, shear, emf), float(volume+wall)
