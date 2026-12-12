"""Two-stage incremental IMEX-SDIRK2 and the shared first-order embedded estimate."""
from typing import Any

import numpy as np

from ..core import Trial
from ..model import EvolutionModel, Model, stage_divergences
from ..momentum import stage_momentum

ETA = 1 - 1/np.sqrt(2.)
DELTA = -1/np.sqrt(2.)


def embedded_velocity(model: EvolutionModel, old: Any, first: Any) -> Any:
    return model.combine((1. - 1./ETA, old), (1./ETA, first))


class SDIRK2:
    name = 'sdirk2'

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid step size')
        momentum = stage_momentum(model)
        old = model.vector(state)
        shift = model.nu*ETA*dt

        n0 = momentum.nonlinear(old)
        f0 = momentum.force(state.t)
        rhs1 = model.combine((1., momentum.mass(old)), (ETA*dt, f0), (-ETA*dt, n0))
        first = momentum.solve(rhs1, mass=1., viscosity=shift)
        del rhs1

        f1 = momentum.force(state.t + ETA*dt)
        n1 = momentum.nonlinear(first.velocity)
        rhs2 = model.combine(
            (1., momentum.mass(first.velocity)), (-model.nu*dt*(1-2*ETA), momentum.linear(first.velocity)),
            (-dt, f0), (dt*(1-DELTA), f1), (dt, n0), (-dt*(1-DELTA), n1),
        )
        second = momentum.solve(rhs2, mass=1., viscosity=shift)

        stages = []
        for solved in (first, second):
            physical, continuity = stage_divergences(model, solved.velocity)
            pressure = model.combine((1./dt, solved.pressure))
            stages.append(model.stage(pressure, solved.residual, physical, continuity_residual=continuity))
        return Trial(model.state(state.t+dt, second.velocity), stages,
                     embedded_velocity(model, old, first.velocity))
