"""IMEX Euler-mr-ccSAV with one frozen correction and unit polynomial factor."""
from typing import Any

import numpy as np

from ..core import Trial
from ..model import Model
from ..momentum import stage_momentum
from ._sav_stage import StageEquation, solve_sav_stage


class IMEXEulerMRSAV:
    name = 'imex_euler_mrsav'

    def __init__(self, gamma: float = 1.) -> None:
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError('gamma must be finite and nonnegative')
        self.gamma = gamma

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite([state.t, state.r]).all():
            raise ValueError('Invalid step size or scalar state')
        momentum = stage_momentum(model)
        old = model.vector(state)
        convection, lifting = momentum.nonlinear_with_lifting(old)
        rhs = model.combine((1., momentum.mass(old)), (dt, momentum.force(state.t)))
        equation = StageEquation(
            dt=dt, shift=model.nu*dt, predictor=state.r,
            scalar_mass=1 + self.gamma*dt, scalar_rhs=state.r,
        )
        velocity, stage, _ = solve_sav_stage(
            momentum, equation, rhs, convection, lifting, order=1, keep_linear=False,
        )
        return Trial(model.state(state.t+dt, velocity, stage.r), [stage])
