"""Stable, linearly stratified perturbation Boussinesq on a closed MAC box."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .core import Stage, State
from .mac.grid import Array, MACGrid
from .mac.kernels import combine_fields, convection
from .mac.operators import MACOperators
from .mac.stokes import StokesBackend, StokesResult, split_columns
from .mac.temperature import TemperatureHelmholtz, temperature_advection
from .mac.wall_stokes import WallReducedStokes
from .model import SolveResult


@dataclass(frozen=True, kw_only=True)
class BoussinesqState(State):
    """MAC face velocities and cell-centred temperature relative to the background."""

    temperature: Array


class MACBoussinesq:
    """Block-diagonal implicit diffusion and a joint zero-work explicit load.

    The box has stationary no-slip walls and zero temperature perturbation
    on all four walls. The force is a packed MAC momentum load and the
    heat source is a cell-centred load. Both are additive.
    """

    def __init__(self, grid: MACGrid, nu: float, gamma: float, alpha: float, *,
                 force: Callable[[float], Array] | None = None,
                 heat_source: Callable[[float], Array] | None = None,
                 backend: StokesBackend | None = None, fft_workers: int = 1) -> None:
        if not np.isfinite([nu, gamma, alpha]).all() or min(nu, gamma, alpha) <= 0:
            raise ValueError('nu, gamma (thermal diffusivity) and alpha must be finite and positive')
        self.grid = grid
        self.nu, self.gamma, self.alpha = float(nu), float(gamma), float(alpha)
        self._thermal_ratio = self.gamma/self.nu
        self._thermal_weight = 1./self.alpha
        if (not np.isfinite([self._thermal_ratio, self._thermal_weight]).all()
                or self._thermal_ratio <= 0 or self._thermal_weight <= 0):
            raise ValueError('Thermal diffusion ratio and energy weight must be finite and positive')
        if backend is not None and getattr(getattr(backend, 'ops', None), 'grid', grid) != grid:
            raise ValueError('Stokes backend grid does not match the Boussinesq model')
        self.ops = MACOperators(grid, matrix_free=True)
        self.temperature_solver = TemperatureHelmholtz(grid, fft_workers=fft_workers)
        self.backend = WallReducedStokes(grid, fft_workers=fft_workers) if backend is None else backend
        self._momentum_force = force
        self._heat_source = heat_source
        self._shape = (grid.ny, grid.nx)
        self._size = grid.size+grid.np
        self._zero_force = np.zeros(self._size)
        self._zero_force.flags.writeable = False
        self.force: Callable[[float], Array] = self._evaluate_force

    def _fields(self, fields: Array) -> tuple[Array, Array]:
        if fields.shape != (self._size,):
            raise ValueError('Expected a packed Boussinesq velocity-temperature field')
        return fields[:self.grid.size], fields[self.grid.size:].reshape(self._shape)

    def vector(self, state: BoussinesqState) -> Array:
        temperature = np.asarray(state.temperature, dtype=float)
        if temperature.shape != self._shape:
            raise ValueError('Temperature must have the cell-centred MAC shape (ny, nx)')
        return np.concatenate((self.grid.pack(state.u, state.v), temperature.ravel()), dtype=float)

    def state(self, t: float, velocity: Array, r: float = 0.) -> BoussinesqState:
        flow, temperature = self._fields(velocity)
        u, v = self.grid.unpack(flow)
        return BoussinesqState(t, u, v, r, temperature=temperature.copy())

    def _evaluate_force(self, t: float) -> Array:
        if self._momentum_force is None and self._heat_source is None:
            return self._zero_force
        result = np.zeros(self._size)
        flow, temperature = self._fields(result)
        if self._momentum_force is not None:
            values = np.asarray(self._momentum_force(t), dtype=float)
            if values.shape != flow.shape or not np.isfinite(values).all():
                raise ValueError('Momentum forcing must be a finite packed MAC face vector')
            flow[:] = values
        if self._heat_source is not None:
            values = np.asarray(self._heat_source(t), dtype=float)
            if values.shape != self._shape or not np.isfinite(values).all():
                raise ValueError('Heat source must be finite with shape (ny, nx)')
            temperature[:] = values
        return result

    def combine(self, *terms: tuple[float, Array]) -> Array:
        first = terms[0][1]
        if all(field.dtype == np.float64 and field.shape == first.shape for _, field in terms):
            return combine_fields(terms)
        total = np.zeros_like(first, dtype=float)
        for coefficient, field in terms:
            total += coefficient*field
        return total

    def inner(self, left: Array, right: Array) -> float:
        cut = self.grid.size
        return float(self.grid.area*(np.dot(left[:cut], right[:cut])
                     + self._thermal_weight*np.dot(left[cut:], right[cut:])))

    def nonlinear(self, velocity: Array) -> Array:
        flow, temperature = self._fields(velocity)
        grid = self.grid
        u, v = grid.unpack(flow)
        cu, cv = convection(u, v, grid.hx, grid.hy)
        # The two arithmetic averages are transposes in the MAC area pairings.
        cv[1:-1, :] -= .5*(temperature[:-1, :]+temperature[1:, :])
        ct = temperature_advection(u, v, temperature, grid.hx, grid.hy)
        ct += (.5*self.alpha)*(v[:-1, :]+v[1:, :])
        result = np.empty(self._size)
        packed_flow, packed_temperature = self._fields(result)
        packed_flow[:grid.nu] = cu[:, 1:-1].ravel()
        packed_flow[grid.nu:] = cv[1:-1, :].ravel()
        packed_temperature[:] = ct
        return result

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        return self.nonlinear(velocity), 0.

    def apply_K(self, velocity: Array) -> Array:
        flow, temperature = self._fields(velocity)
        result = np.empty(self._size)
        out_flow, out_temperature = self._fields(result)
        out_flow[:] = self.ops.apply_K(flow)
        np.multiply(self.temperature_solver.apply_K(temperature), self._thermal_ratio, out=out_temperature)
        return result

    def apply_G(self, pressure: Array) -> Array:
        result = np.zeros(self._size)
        result[:self.grid.size] = self.ops.apply_G(pressure)
        return result

    def apply_D(self, velocity: Array) -> Array:
        flow, _ = self._fields(velocity)
        return self.ops.apply_D(flow)

    def max_abs(self, field: Array) -> float:
        return float(np.max(np.abs(field), initial=0.))

    def physical_divergence_inf(self, velocity: Array) -> float:
        return self.max_abs(self.apply_D(velocity))

    def stage_divergences(self, velocity: Array) -> tuple[float, float]:
        flow, _ = self._fields(velocity)
        divergence = self.max_abs(self.ops.apply_D(flow))
        # Temperature amplitude must not relax the momentum continuity check.
        if not np.isfinite(divergence) or divergence > 1e-8*(1.+self.max_abs(flow)):
            raise RuntimeError(f'Boussinesq full MAC divergence={divergence:.3e}')
        return divergence, divergence

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> SolveResult:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def solve_columns(self, columns: Sequence[Array], *, mass: float,
                      viscosity: float) -> list[SolveResult]:
        if not columns:
            return []
        pairs = [self._fields(column) for column in columns]
        uv_rhs = np.column_stack([uv for uv, _ in pairs])
        temperature_rhs = np.stack([theta for _, theta in pairs])
        temperatures, thermal_residuals = self.temperature_solver.solve_with_residuals(
            temperature_rhs, mass=mass, diffusivity=viscosity*self._thermal_ratio,
        )
        stokes = self.backend.solve(uv_rhs, mass=mass, viscosity=viscosity)
        fields = np.empty((len(pairs), self._size))
        fields[:, :self.grid.size] = stokes.velocity.T
        fields[:, self.grid.size:] = temperatures.reshape(len(pairs), self.grid.np)
        return [StokesResult(field, flow.pressure, max(flow.residual, float(heat_residual)), flow.divergence_inf)
                for field, flow, heat_residual in zip(fields, split_columns(stokes), thermal_residuals, strict=True)]

    def stage(self, pressure: Array, residual: float, divergence_inf: float, r: float = 0.,
              candidates: Sequence[float] = (), root_residuals: Sequence[float] = (),
              scalar_residual: float = 0., *, continuity_residual: float = float('nan')) -> Stage:
        return Stage(pressure, residual, divergence_inf, r, list(candidates), list(root_residuals),
                     scalar_residual, continuity_residual)

    def diagnostics(self, state: BoussinesqState) -> dict[str, float]:
        fields = self.vector(state)
        velocity, temperature = self._fields(fields)
        momentum, heat = self._fields(self.force(state.t))
        thermal_area = self.grid.area*self._thermal_weight
        kinetic = .5*self.grid.inner(velocity, velocity)
        thermal = .5*thermal_area*float(np.vdot(temperature, temperature))
        velocity_gradient = self.grid.inner(velocity, self.ops.apply_K(velocity))
        temperature_gradient = thermal_area*float(np.vdot(temperature, self.temperature_solver.apply_K(temperature)))
        viscous_dissipation, thermal_dissipation = self.nu*velocity_gradient, self.gamma*temperature_gradient
        momentum_power = self.grid.inner(momentum, velocity)
        heat_power = thermal_area*float(np.vdot(heat, temperature))
        return {
            'kinetic': kinetic, 'thermal_energy': thermal, 'total_energy': kinetic+thermal,
            'modified_energy': kinetic+thermal+.5*(state.r-1.)**2, 'r': state.r,
            'divergence_inf': self.physical_divergence_inf(fields),
            'h1_seminorm_squared': velocity_gradient+temperature_gradient,
            'viscous_dissipation': viscous_dissipation, 'thermal_dissipation': thermal_dissipation,
            'dissipation': viscous_dissipation+thermal_dissipation,
            'momentum_power': momentum_power, 'heat_power': heat_power, 'power': momentum_power+heat_power,
        }
