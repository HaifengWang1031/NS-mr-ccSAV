"""The two linear responses, frozen scalar equation and checks for one SAV stage."""
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ..core import Stage
from ..model import EvolutionModel, stage_divergences
from ..momentum import Momentum
from .scalar_correction import _negative_response_limit, solve_scalar_stage

STAGE_TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True, kw_only=True)
class StageEquation:
    """Known coefficients before solving a stage. Resident scalar operands stay on device."""
    dt: float
    shift: float
    predictor: Any
    scalar_mass: float
    scalar_rhs: Any

    def velocity(self, model: EvolutionModel, v: Any, w: Any, coupling: Any) -> Any:
        return model.combine((1., v), (-self.dt*coupling, w))

    def pressure(self, model: EvolutionModel, p: Any, q: Any, coupling: Any) -> Any:
        # Pressure is the stage increment divided by the time step.
        return model.combine((1/self.dt, p), (-coupling, q))

    def scalar_residual(self, r: Any, factor: Any, work: Any) -> Any:
        defect = self.scalar_mass*r - self.scalar_rhs + self.dt*factor*work
        return abs(defect)/(1 + abs(self.scalar_rhs) + abs(r))


class _FieldChecks(NamedTuple):
    linear: Any
    residual: float
    physical_divergence: float
    continuity: float
    velocity_norm: float


def solve_sav_stage(momentum: Momentum, equation: StageEquation, rhs: Any, convection: Any,
                    lifting: float, *, order: int, keep_linear: bool) -> tuple[Any, Stage, Any]:
    """Return velocity, stage diagnostics and the linear load needed by later stages."""
    model = momentum.model
    first, second = momentum.solve_columns([rhs, convection], mass=1., viscosity=equation.shift)
    v, w = first.velocity, second.velocity
    # SDIRK3 may fuse the two reductions. Preserve the original order for Euler and SDIRK2.
    if order == 3:
        alpha, beta = momentum.pair_responses(convection, v, w)
    else:
        alpha, beta = momentum.pair(convection, v), momentum.pair(convection, w)
    if beta < 0. and beta < _negative_response_limit(momentum.cauchy_scale(convection, w)):
        raise RuntimeError('Negative Stokes response energy')
    update = solve_scalar_stage(equation.predictor, equation.dt, equation.scalar_mass,
                                equation.scalar_rhs, alpha + lifting, max(beta, 0.), order=order)
    velocity = equation.velocity(model, v, w, update.coupling)
    pressure = equation.pressure(model, first.pressure, second.pressure, update.coupling)
    work = momentum.pair(convection, velocity) + lifting
    scalar_residual = equation.scalar_residual(update.r, update.factor, work)
    checks = _check_fields(
        momentum, equation, velocity, pressure, rhs, convection, update.coupling, keep_linear, use_fused=order == 3,
    )
    residual, continuity = checks.residual, checks.continuity
    if order == 1 and not np.isfinite([update.r, checks.physical_divergence,
                                        checks.velocity_norm, model.max_abs(pressure)]).all():
        raise RuntimeError('Nonfinite IMEX Euler SAV stage')
    if (not np.isfinite([residual, scalar_residual, continuity]).all()
            or residual > STAGE_TOLERANCE or scalar_residual > STAGE_TOLERANCE
            or continuity > STAGE_TOLERANCE*(1 + checks.velocity_norm)):
        raise RuntimeError(f'SAV stage residuals {residual}, {scalar_residual}, divergence {continuity}')
    stage = model.stage(pressure, residual, checks.physical_divergence, update.r,
                        scalar_residual=scalar_residual, continuity_residual=continuity)
    return velocity, update.record(stage), checks.linear


def _check_fields(momentum: Momentum, equation: StageEquation, velocity: Any, pressure: Any,
                  rhs: Any, convection: Any, coupling: float, keep_linear: bool, *,
                  use_fused: bool) -> _FieldChecks:
    model = momentum.model
    response = equation.dt*coupling
    fused = getattr(model, 'fused_stage_check', None) if use_fused else None
    if fused is not None:
        checks = fused(velocity, pressure, rhs, convection, shift=equation.shift,
                       dt=equation.dt, response=response)
        if checks is not None:
            # Only the no-slip MAC stencil has identical physical and algebraic divergence.
            linear, residual, divergence, vmax = checks
            return _FieldChecks(linear, residual, divergence, divergence, vmax)
    check = momentum.stage_linear_residual if use_fused else momentum.unfused_stage_residual
    linear, residual = check(velocity, pressure, rhs, convection, shift=equation.shift, dt=equation.dt,
                             response=response, keep_linear=keep_linear)
    physical, continuity = stage_divergences(model, velocity)
    return _FieldChecks(linear, residual, physical, continuity, model.max_abs(velocity))
