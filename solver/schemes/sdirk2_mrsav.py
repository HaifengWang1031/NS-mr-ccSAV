"""Incremental SDIRK2-mr-ccSAV with one frozen correction per stage."""
from typing import Any

import numpy as np

from ..core import Trial
from ..model import Model
from ..momentum import stage_momentum
from ._sav_stage import StageEquation, solve_sav_stage
from .sdirk2 import DELTA, ETA, embedded_velocity


class SDIRK2MRSAV:
    name = 'sdirk2_mrsav'

    def __init__(self, gamma: float = 1.) -> None:
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError('gamma must be finite and nonnegative')
        self.gamma = gamma

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid step size')
        momentum = stage_momentum(model)
        old = model.vector(state)
        shift = model.nu*ETA*dt
        scalar_mass = 1 + self.gamma*ETA*dt

        # Stage 1 uses the old node for both explicit terms and the scalar predictor.
        n0, lifting0 = momentum.nonlinear_with_lifting(old)
        f0 = momentum.force(state.t)
        rhs1 = model.combine((1., momentum.mass(old)), (ETA*dt, f0))
        equation1 = StageEquation(dt=dt, shift=shift, predictor=state.r,
                                  scalar_mass=scalar_mass, scalar_rhs=state.r)
        first, stage1, linear1 = solve_sav_stage(
            momentum, equation1, rhs1, model.combine((ETA, n0)), ETA*lifting0,
            order=2, keep_linear=True,
        )
        del rhs1

        # Stage 2 applies the same explicit weights to convection and lifting work.
        n1, lifting1 = momentum.nonlinear_with_lifting(first)
        f1 = momentum.force(state.t + ETA*dt)
        rhs2 = model.combine((1., momentum.mass(first)), (-model.nu*dt*(1-2*ETA), linear1),
                             (-dt, f0), (dt*(1-DELTA), f1))
        convection = model.combine((-1., n0), (1-DELTA, n1))
        lifting = -lifting0 + (1-DELTA)*lifting1
        equation2 = StageEquation(dt=dt, shift=shift, predictor=stage1.r,
                                  scalar_mass=scalar_mass, scalar_rhs=(1-self.gamma*dt*(1-2*ETA))*stage1.r)
        second, stage2, _ = solve_sav_stage(
            momentum, equation2, rhs2, convection, lifting, order=2, keep_linear=False,
        )
        return Trial(model.state(state.t+dt, second, stage2.r), [stage1, stage2],
                     embedded_velocity(model, old, first))
