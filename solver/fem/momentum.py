"""Consistent FEM weak loads for the shared time-stage algebra."""
from collections.abc import Sequence

import numpy as np

from ..model import SolveResult
from ..momentum import Momentum
from .model import FEMModel
from .space import Array


class FEMMomentum(Momentum):
    def __init__(self, model: FEMModel) -> None:
        super().__init__(model)
        self.fem = model

    def mass(self, velocity: Array) -> Array:
        return np.asarray(self.fem.mass @ self.fem._velocity(velocity))

    def linear(self, velocity: Array) -> Array:
        load = np.asarray(self.fem.linear_stiffness @ self.fem._velocity(velocity))
        boundary = self.fem._boundary_terms
        return load if boundary is None else load + boundary.weak

    def gradient(self, pressure: Array) -> Array:
        return np.asarray(-self.fem.divergence.T @ self.fem._pressure(pressure))

    def force(self, t: float) -> Array:
        return self.mass(self.fem.force(t))

    def nonlinear(self, velocity: Array) -> Array:
        return self.nonlinear_with_lifting(velocity)[0]

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        return self.fem.nonlinear_load_with_lifting(velocity)

    def pair(self, load: Array, velocity: Array) -> float:
        return float(load @ self.fem._velocity(velocity))

    def cauchy_scale(self, load: Array, velocity: Array) -> float:
        dual_norm_squared = float(load @ self.fem._mass_factor.solve(load))
        return float(np.sqrt(max(0., dual_norm_squared)*self.fem.inner(velocity, velocity)))

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> SolveResult:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def solve_columns(self, columns: Sequence[Array], *, mass: float, viscosity: float) -> list[SolveResult]:
        if not len(columns):
            return []
        loads, constraint = self.fem._stokes_rhs(columns, viscosity=viscosity, weak_load=True)
        solutions = self.fem.stokes.solve_load_columns(loads, mass=mass, viscosity=viscosity,
                                                       divergence_rhs=constraint)
        return self.fem._stokes_responses(solutions)

    def residual(self, defect: Array, rhs: Array, convection: Array | None = None, factor: float = 0.) -> float:
        # The numerator is the true consistent-mass coefficient defect. The
        # lower-bound denominator makes this stricter than the old criterion.
        denominator = 1+float(self.fem.stokes.load_norm_lower_bound(rhs))
        if convection is not None:
            denominator += factor*float(self.fem.stokes.load_norm_lower_bound(convection))
        return self.fem.max_abs(self.fem._mass_factor.solve(defect))/denominator
