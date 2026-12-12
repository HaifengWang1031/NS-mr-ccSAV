"""Stage momentum representation, independent of physical velocity storage.

The default adapter preserves the original Riesz/coefficient arithmetic. A FEM
model can supply weak loads instead without duplicating any RK or SAV formulas.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np

from .model import Model, SolveResult


class Momentum:
    def __init__(self, model: Model) -> None:
        self.model = model

    def mass(self, velocity: Any) -> Any:
        return velocity

    def linear(self, velocity: Any) -> Any:
        return self.model.apply_K(velocity)

    def gradient(self, pressure: Any) -> Any:
        return self.model.apply_G(pressure)

    def force(self, t: float) -> Any:
        return self.model.force(t)

    def force_term(self, weights: np.ndarray, forces: list[Any], dt: float) -> tuple[float, Any]:
        """Return one (coefficient, load) term for the stage RHS combination."""
        return dt, self.model.combine(*zip(weights, forces))

    def nonlinear(self, velocity: Any) -> Any:
        return self.model.nonlinear(velocity)

    def nonlinear_with_lifting(self, velocity: Any) -> tuple[Any, float]:
        return self.model.nonlinear_with_lifting(velocity)

    def pair(self, load: Any, velocity: Any) -> float:
        return self.model.inner(load, velocity)

    def pair_responses(self, load: Any, first: Any, second: Any) -> tuple[float, float]:
        """Pair the same load with the two independent Stokes responses."""
        return self.pair(load, first), self.pair(load, second)

    def cauchy_scale(self, load: Any, velocity: Any) -> float:
        return float(np.sqrt(self.model.inner(load, load)*self.model.inner(velocity, velocity)))

    def solve(self, rhs: Any, *, mass: float, viscosity: float) -> SolveResult:
        return self.model.solve(rhs, mass=mass, viscosity=viscosity)

    def solve_columns(self, columns: Sequence[Any], *, mass: float, viscosity: float) -> list[SolveResult]:
        return self.model.solve_columns(columns, mass=mass, viscosity=viscosity)

    def unfused_stage_residual(self, velocity: Any, pressure: Any, rhs: Any, convection: Any,
                              *, shift: float, dt: float, response: float,
                              keep_linear: bool) -> tuple[Any, float]:
        """Check the combined stage equation and retain its linear load if needed later."""
        linear = self.linear(velocity)
        defect = self.model.combine((1., self.mass(velocity)), (shift, linear),
                                    (dt, self.gradient(pressure)), (-1., rhs), (response, convection))
        return linear if keep_linear else None, self.residual(defect, rhs, convection, abs(response))

    # A model can specialize the SDIRK3 reduction while retaining the original
    # coefficient-space calculation for the first two orders.
    stage_linear_residual = unfused_stage_residual

    def residual(self, defect: Any, rhs: Any, convection: Any = None, factor: float = 0.) -> float:
        denominator = 1+self.model.max_abs(rhs)
        if convection is not None:
            denominator += factor*self.model.max_abs(convection)
        return self.model.max_abs(defect)/denominator


def stage_momentum(model: Model) -> Momentum:
    factory = getattr(model, 'stage_momentum', None)
    return Momentum(model) if factory is None else factory()
