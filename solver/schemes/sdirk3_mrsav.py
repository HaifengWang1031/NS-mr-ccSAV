"""Four-stage SDIRK3-mr-ccSAV with exactly two frozen scalar corrections per stage."""
from typing import Any
import numpy as np
from ..core import Trial
from ..model import Model, stage_divergences
from ..momentum import stage_momentum
from .scalar_correction import solve_scalar_stage
from .sdirk3 import C, D, known_terms, embedded_velocity


class SDIRK3MRSAV:
    name = 'sdirk3_mrsav'

    def __init__(self, gamma: float = 1.) -> None:
        if not np.isfinite(gamma) or gamma < 0: raise ValueError('gamma must be finite and nonnegative')
        self.gamma = gamma

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        return self.step_from_vector(model, state, dt)

    def step_from_vector(self, model: Model, state: Any, dt: float, old: Any = None) -> Trial:
        """Advance using an optional already packed vector of the same input state."""
        if not np.isfinite(dt) or dt <= 0: raise ValueError('Invalid step size')
        momentum = stage_momentum(model)
        velocities = [model.vector(state) if old is None else old]
        linear: list[Any] = []
        scalars = [state.r]
        stages = []
        nonlinear = [momentum.nonlinear_with_lifting(velocities[0])]
        forces = [momentum.force(state.t+C[j]*dt) for j in range(4)]
        check_stage = getattr(model, 'fused_stage_check', None)
        for i in range(4):
            convection, force, lifting = known_terms(momentum, nonlinear, forces, i, dt)
            rhs = model.combine((1., momentum.mass(velocities[-1])), force,
                                *[(-model.nu*dt*D[i,j], linear[j])
                                  for j in range(i)])
            scalar_rhs = scalars[-1]-self.gamma*dt*sum(D[i,j]*scalars[j+1] for j in range(i))
            solved = momentum.solve_columns([rhs, convection], mass=1., viscosity=model.nu*dt*D[i,i])
            V, W = solved[0].velocity, solved[1].velocity
            alpha, beta = momentum.pair_responses(convection, V, W)
            alpha += lifting
            if beta < 0.:
                scale = momentum.cauchy_scale(convection,W)
                if beta < -1e-12*(1+scale):
                    raise RuntimeError('Negative Stokes response energy')
            beta = max(beta, 0.)
            scalar_update = solve_scalar_stage(scalars[-1],dt,1+self.gamma*dt*D[i,i],
                                               scalar_rhs,alpha,beta,order=3)
            r, coupling = scalar_update.r, scalar_update.coupling
            response = dt*coupling
            velocity = model.combine((1., V), (-response, W))
            pressure = model.combine((1/dt, solved[0].pressure), (-coupling, solved[1].pressure))
            scalar = (1+self.gamma*dt*D[i,i])*r-scalar_rhs + dt*scalar_update.factor*(momentum.pair(convection,velocity)+lifting)
            scalar_residual = abs(scalar)/(1+abs(scalar_rhs)+abs(r))
            shift = model.nu*dt*D[i,i]
            checked = None if check_stage is None else check_stage(
                velocity, pressure, rhs, convection, shift=shift, dt=dt, response=response,
            )
            if checked is None:
                linear_velocity, residual = momentum.stage_linear_residual(
                    velocity, pressure, rhs, convection, shift=shift, dt=dt, response=response,
                    keep_linear=i < 3,
                )
                physical_divergence, continuity = stage_divergences(model, velocity)
                vmax = model.max_abs(velocity)
            else:
                linear_velocity, residual, continuity, vmax = checked
                physical_divergence = continuity
            if not np.isfinite([residual,scalar_residual,continuity]).all() or residual>1e-8 \
                    or scalar_residual>1e-8 or continuity>1e-8*(1+vmax):
                raise RuntimeError(f'SAV stage residuals {residual}, {scalar_residual}, divergence {continuity}')
            velocities.append(velocity)
            if i < 3:
                linear.append(linear_velocity)
                nonlinear.append(momentum.nonlinear_with_lifting(velocity))
            scalars.append(r)
            stages.append(scalar_update.record(model.stage(pressure, residual, physical_divergence, r,
                                      scalar_residual=scalar_residual, continuity_residual=continuity)))
        return Trial(model.state(state.t+dt, velocities[-1], scalars[-1]), stages,
                     embedded_velocity(model, velocities))
