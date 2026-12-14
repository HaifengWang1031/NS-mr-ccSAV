"""Four-stage, third-order incremental IMEX-SDIRK scheme from Obsidian note 02."""
from typing import Any

import numpy as np

from ..core import Trial
from ..model import EvolutionModel, Model, stage_divergences
from ..momentum import Momentum, stage_momentum

D = np.array([[1/4, 0, 0, 0], [3/10, 1/4, 0, 0],
              [-31/220, 1/11, 1/4, 0], [31/198, 5/132, -4/9, 1/4]])
DHAT = np.array([[1/4, 0, 0, 0], [-33/50, 121/100, 0, 0],
                 [239/400, -71/100, 5/16, 0],
                 [-1/48, -17/66, 235/528, -1/6]])
C = np.array([0., 1/4, 4/5, 1., 1.])
_EMBEDDED_WEIGHTS = (2/3, -128/99, 50/33, 1/9)


def embedded_velocity(model: EvolutionModel, velocities: list[Any]) -> Any:
    """Second-order stage combination; velocities are the node and four stages."""
    w0, w1, w2, w3 = _EMBEDDED_WEIGHTS
    return model.combine((w0, velocities[0]), (w1, velocities[1]), (w2, velocities[2]), (w3, velocities[3]))


def _convection_terms(weights: np.ndarray, nonlinear: list[tuple[Any, float]]) -> tuple[list[tuple[float, Any]], float]:
    pairs = [(weight, load) for weight, (load, _) in zip(weights, nonlinear)]
    work = float(sum(weight*value for weight, (_, value) in zip(weights, nonlinear)))
    return pairs, work


def known_terms(momentum: Momentum, nonlinear: list[tuple[Any, float]], forces: list[Any],
                i: int, dt: float) -> tuple[Any, tuple[float, Any], float]:
    """Incremental explicit force/convection and lifting pairing for stage i (0-based)."""
    weights = DHAT[i, :i+1]
    terms, lifting_work = _convection_terms(weights, nonlinear)
    convection = momentum.model.combine(*terms)
    force = momentum.force_term(weights, forces[:i+1], dt)
    return convection, force, lifting_work


class SDIRK3:
    name = 'sdirk3'

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid step size')
        momentum = stage_momentum(model)
        velocities = [model.vector(state)]
        linear: list[Any] = []
        stages = []
        nonlinear = [momentum.nonlinear_with_lifting(velocities[0])]
        forces = [momentum.force(state.t+C[j]*dt) for j in range(4)]
        for i in range(4):
            convection, force, _ = known_terms(momentum, nonlinear, forces, i, dt)
            rhs = model.combine((1., momentum.mass(velocities[-1])), force, (-dt, convection),
                                *[(-model.nu*dt*D[i,j], linear[j])
                                  for j in range(i)])
            solved = momentum.solve(rhs, mass=1., viscosity=model.nu*dt*D[i,i])
            velocities.append(solved.velocity)
            if i < 3:
                linear.append(momentum.linear(solved.velocity))
                nonlinear.append(momentum.nonlinear_with_lifting(solved.velocity))
            physical_divergence,continuity=stage_divergences(model,solved.velocity)
            stages.append(model.stage(model.combine((1/dt, solved.pressure)), solved.residual,
                                      physical_divergence,
                                      continuity_residual=continuity))
        return Trial(model.state(state.t+dt, velocities[-1]), stages,
                     embedded_velocity(model, velocities))
