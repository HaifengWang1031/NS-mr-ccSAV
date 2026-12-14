"""Smooth moving lid and imposed vertical flux for planar Legendre MHD.

The laboratory-frame tangential electric field vanishes in the weak form.
The moving top therefore has eta*j = g*B0, not a homogeneous current trace.
Only the deviations from the stationary lifts are stored in the state.
"""
from collections.abc import Callable

import numpy as np

from ._mhd_fields import rotation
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


def lifting_power(fields: tuple[Array, ...], lift: tuple[Array, Array, Array]) -> Array:
    """Power density of rotation and Lorentz force against the velocity lift.

    The uniform magnetic lift contributes no induction work since its curl is zero.
    """
    u, v, bx, by, omega, j = fields
    return (-omega*v+j*by)*lift[0] + (omega*u-j*bx)*lift[1]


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
        fields = self.sample(velocity)
        work = lifting_power(fields, self._lift)
        return rotation(self.X, self.Y, self.weight, fields), float(np.sum(self.weight*work))
