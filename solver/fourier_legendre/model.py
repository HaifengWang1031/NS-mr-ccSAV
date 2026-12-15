"""Bandaru MHD on one periodic channel wavelength, in energy coordinates."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import Stage
from ..model import SolveResult
from ._compact_diagonal import CompactDiagonal
from ._compact_fields import CompactTransforms
from ._compact_modes import CompactModes
from .fields import Transforms
from .modes import Diagonal, Modes
from .space import Array, ChannelSpace, Fields


@dataclass(frozen=True)
class ChannelState:
    t: float
    coefficients: Array
    r: float
    space: ChannelSpace
    weight: float
    wall_amplitude: float


@dataclass
class Response:
    velocity: Array
    pressure: Array
    residual: float
    divergence_inf: float


class FourierLegendreMHD:
    """Stationary no-slip walls with prescribed Bz=A*cos(kappa*x) on both walls.

    Coefficients are real, packed as (velocity, magnetic perturbation) in the
    joint energy metric. The imposed pressure drop is an unscaled external force.
    """

    def __init__(self, space: ChannelSpace, *, beta: float, epsilon: float, Q: float,
                 drive: float = 1., wall_amplitude: float = 1., tolerance: float = 1.e-10) -> None:
        if (not np.isfinite([beta, epsilon, Q, drive, wall_amplitude, tolerance]).all()
                or min(beta, epsilon, Q, tolerance) <= 0):
            raise ValueError('Require positive beta, epsilon, Q, tolerance and finite data')
        self.Q: float | None = Q
        self.beta: float | None = beta
        self._build(space, nu=epsilon, eta=1/beta, c=(1/beta)/space.kappa, m=space.kappa/Q,
                    drive=drive, wall_amplitude=wall_amplitude, tolerance=tolerance)

    def _build(self, space: ChannelSpace, *, nu: float, eta: float, c: float, m: float,
               drive: float, wall_amplitude: float, tolerance: float, compact: bool = False) -> None:
        """Set both nonlinear coefficients before constructing the energy coordinates."""
        self.space, self.nu, self.eta = space, nu, eta
        self.drive, self.wall_amplitude = drive, wall_amplitude
        self.c, self.m = c, m
        self.weight, self.tolerance = self.m/self.c, tolerance
        self.modes: Modes | CompactModes
        self.op: Diagonal
        self.transforms: Transforms
        if compact:
            self.modes = CompactModes.build(space, self.weight)
            self.op = CompactDiagonal(space, self.modes, self.eta/self.nu)
            self.transforms = CompactTransforms(space, self.op, wall_amplitude, self.weight)
        else:
            self.modes = Modes.build(space, self.weight)
            self.op = Diagonal(space, self.modes, self.eta/self.nu)
            self.transforms = Transforms(space, self.modes, self.op, wall_amplitude, self.weight)
        self.x, self.z = space.x[:, None], space.quadrature[0][None, :]
        self.size = self.op.size
        self._zero = np.zeros(self.size)
        self._zero.flags.writeable = False
        self._pressure = np.empty(0)
        load = np.zeros(space.shape)
        load[0, 0] = 2*np.sqrt(space.length)*drive*self.op.mean_axial
        self.drive_load = load.ravel()
        self.drive_load.flags.writeable = False
        self._drive: Callable[[float], Array] = lambda t: self.drive_load
        self.force: Callable[[float], Array] = self._drive

    def initial(self) -> ChannelState:
        return self.state(0., self._zero)

    def state(self, t: float, velocity: Array, r: float = 0.) -> ChannelState:
        if (not np.isfinite([t, r]).all() or velocity.shape != (self.size,)
                or velocity.dtype.kind not in 'fiu' or not np.isfinite(velocity).all()):
            raise ValueError('Invalid real channel coefficients, time or scalar')
        return ChannelState(t, np.asarray(velocity, dtype=float), r, self.space,
                            self.weight, self.wall_amplitude)

    def vector(self, state: ChannelState) -> Array:
        if (state.space != self.space or state.wall_amplitude != self.wall_amplitude
                or state.weight != self.weight or state.coefficients.shape != (self.size,)):
            raise ValueError('Incompatible state. Use transfer to change the magnetic weight.')
        return state.coefficients

    def transfer(self, previous: ChannelState, *, t: float = 0.) -> ChannelState:
        """Start another Q point at the same physical fields, including the mean mode."""
        if (previous.space != self.space or previous.wall_amplitude != self.wall_amplitude
                or previous.weight <= 0):
            raise ValueError('Changing geometry or imposed field requires a new projection')
        y = previous.coefficients.copy()
        y[self.size//2:] *= np.sqrt(self.weight/previous.weight)
        return self.state(t, y, previous.r)

    def _grid(self, field: Array | float) -> Array:
        a = np.asarray(field)
        if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
            raise ValueError('Expected finite real samples on [x,z]')
        return np.broadcast_to(a, (self.x.size, self.z.size))

    def project(self, u: Array | float, w: Array | float, bx: Array | float, bz: Array | float) -> Array:
        return self.transforms.project(self._grid(u), self._grid(w), self._grid(bx), self._grid(bz))

    def load(self, fx: Array | float, fz: Array | float, g: Array | float = 0.) -> Array:
        """Momentum and magnetic-potential sources. Replacing force also replaces drive."""
        return self.transforms.load(self._grid(fx), self._grid(fz), self._grid(g))

    def sample(self, vector: Array) -> Fields:
        return self.transforms.sample(vector)

    def evaluate(self, state: ChannelState, x: Array, z: Array) -> Fields:
        return self.transforms.evaluate(self.vector(state), x, z, self.modes)

    def nonlinear(self, velocity: Array) -> Array:
        return self.transforms.nonlinear(velocity, self.c, self.m)

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        # The fixed harmonic lift has zero current and no extra work.
        return self.nonlinear(velocity), 0.

    def apply_K(self, velocity: Array) -> Array:
        return self.op.rates*velocity

    def apply_G(self, pressure: Array) -> Array:
        if pressure.size:
            raise ValueError('Periodic pressure was eliminated')
        return self._zero

    def apply_D(self, velocity: Array) -> Array:
        return self.op.divergence(velocity)[0][0]

    def stage_divergences(self, velocity: Array) -> tuple[float, float]:
        modal, physical = self.op.checks(velocity)
        return float(physical.max()), float(modal.max())

    def physical_divergence_inf(self, velocity: Array) -> float:
        return self.stage_divergences(velocity)[0]

    def solve_columns(self, columns: Sequence[Array], *, mass: float, viscosity: float) -> list[SolveResult]:
        if not columns:
            return []
        rhs = np.stack(columns)
        if (rhs.shape != (len(columns), self.size) or rhs.dtype.kind not in 'fiu'
                or not np.isfinite([mass, viscosity]).all() or mass < 0 or viscosity < 0
                or mass+viscosity == 0 or not np.isfinite(rhs).all()):
            raise ValueError('Invalid shifted system')
        solutions, batch = self.op.solve_checked(rhs, mass, viscosity, self.tolerance)
        if not batch.valid.all():
            raise RuntimeError(f'Channel spectral solve failed per-column checks: {batch.rows(np)}')
        return [Response(q, self._pressure, float(error), float(div))
                for q, error, div in zip(solutions, batch.residual, batch.divergence, strict=True)]

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> SolveResult:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def combine(self, *terms: tuple[float, Array]) -> Array:
        coefficient, field = terms[0]
        out = coefficient*field
        for coefficient, field in terms[1:]:
            out += coefficient*field
        return out

    def inner(self, left: Array, right: Array) -> float:
        return float(left@right)

    def max_abs(self, field: Array) -> float:
        return float(np.abs(field).max(initial=0.))

    def stage(self, pressure: Array, residual: float, divergence_inf: float,
              r: float = 0., candidates: Sequence[float] = (), root_residuals: Sequence[float] = (),
              scalar_residual: float = 0., *, continuity_residual: float = float('nan')) -> Stage:
        return Stage(self._pressure, residual, divergence_inf, r, list(candidates),
                     list(root_residuals), scalar_residual, continuity_residual)

    def diagnostics(self, state: ChannelState) -> dict[str, float]:
        values = diagnostics(self.transforms, self.vector(state), self.nu, self.drive, state.r)
        if self.force is not self._drive:
            # A custom callback replaces the prescribed pressure gradient.
            values.pop('drive_power_integral')
        return values


def diagnostics(tables: Transforms, vector: Any, nu: float, drive: float, r: float) -> dict[str, float]:
    """Physical integrals and x-averaged centerline observables on CPU or CUDA."""
    op = tables.op
    xp = op.xp
    _, physical = op.checks(vector)
    u, bx, bz = tables.center(vector)
    q2 = vector*vector
    kinetic, perturbation = .5*q2.reshape(2, -1).sum(axis=1)
    magnetic = perturbation+tables.background_energy
    viscous, ohmic = nu*(op.rates*q2).reshape(2, -1).sum(axis=1)
    flux = 2*(vector[:op.shape[-1]]@op.mean_axial)/np.sqrt(tables.space.length)
    values = xp.stack((physical[0, 0], physical[0, 1], kinetic, magnetic, perturbation,
                       kinetic+magnetic, viscous, ohmic, viscous+ohmic, flux, u.mean(),
                       (bx*bx+bz*bz).mean(), xp.sqrt((bz*bz).mean()), drive*flux*tables.space.length))
    if xp is not np:
        values = values.get()
    names = ('divergence_inf', 'magnetic_divergence_inf', 'kinetic_energy_integral',
             'magnetic_energy_integral', 'perturbation_magnetic_energy_integral', 'total_energy_integral',
             'viscous_dissipation_integral', 'ohmic_dissipation_integral', 'total_dissipation_integral',
             'mean_flow_rate', 'centerline_velocity', 'core_magnetic_energy', 'core_normal_rms',
             'drive_power_integral')
    return dict(zip(names, map(float, values), strict=True), r=r,
                background_magnetic_energy_integral=float(tables.background_energy))
