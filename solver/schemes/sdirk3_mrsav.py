"""Four-stage SDIRK3-mr-ccSAV with exactly two frozen scalar corrections per stage."""
from contextlib import AbstractContextManager
from typing import Any, NamedTuple, Protocol, cast

import numpy as np

from ..core import Stage, Trial
from ..model import EvolutionModel, Model, stage_divergences
from ..momentum import stage_momentum
from .scalar_correction import _negative_response_limit, solve_scalar_stage
from .sdirk3 import C, D, DHAT, _EMBEDDED_WEIGHTS, _convection_terms, embedded_velocity

_STAGE_TOLERANCE = 1e-8
_Term = tuple[float, Any]


class _DeviceLoads(NamedTuple):
    rhs: Any
    convection: Any
    checks: Any


class _DeviceResponses(NamedTuple):
    loads: _DeviceLoads
    v: Any
    w: Any
    p: Any
    q: Any


class _DeviceCorrection(NamedTuple):
    first: Any
    r: Any
    factor: Any
    coupling: Any
    valid: Any


class _StageDevice(Protocol):
    """One SDIRK3-SAV trial's operations on resident fields and scalars."""
    @property
    def context(self) -> AbstractContextManager[Any]: ...

    @property
    def scalar(self) -> Any: ...

    def nonlinear(self, velocity: Any) -> tuple[Any, Any]: ...
    def force_term(self, weights: np.ndarray, dt: float) -> _Term: ...
    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> Any: ...
    def solve_stage(self, loads: Any, *, shift: float) -> _DeviceResponses: ...
    def combine_into(self, out: Any, *terms: _Term) -> None: ...
    def correct(self, predictor: Any, dt: float, d: float, rhs: Any,
                solved: _DeviceResponses, lifting: Any) -> _DeviceCorrection: ...
    def work(self, load: Any, velocity: Any, lifting: Any) -> Any: ...
    def check(self, velocity: Any, pressure: Any, loads: _DeviceLoads,
              predictor: Any, correction: _DeviceCorrection, scalar_residual: Any, *,
              shift: float, dt: float, response: Any) -> tuple[Any, Any]: ...
    def finish(self, t: float, velocity: Any, r: Any, embedded: Any,
               linear: Any, stages: list[Any]) -> Trial: ...


class _DeviceModel(EvolutionModel, Protocol):
    nu: float

    def _sdirk3_mrsav_device(self, state: Any) -> _StageDevice: ...


def _scalar_residual(d: float, r: Any, rhs: Any, dt: float, factor: Any, work: Any) -> Any:
    return abs(d*r-rhs+dt*factor*work)/(1+abs(rhs)+abs(r))


class SDIRK3MRSAV:
    name = 'sdirk3_mrsav'

    def __init__(self, gamma: float = 1.) -> None:
        if not np.isfinite(gamma) or gamma < 0: raise ValueError('gamma must be finite and nonnegative')
        self.gamma = gamma

    def step(self, model: Model | _DeviceModel, state: Any, dt: float) -> Trial:
        return self.step_from_vector(model, state, dt)

    def step_from_vector(self, model: Model | _DeviceModel, state: Any, dt: float,
                         old: Any = None) -> Trial:
        """Advance using an optional already packed vector of the same input state."""
        if not np.isfinite(dt) or dt <= 0: raise ValueError('Invalid step size')
        create_device = getattr(model, '_sdirk3_mrsav_device', None)
        device: _StageDevice | None = None if create_device is None else create_device(state)
        if device is not None:
            with device.context:
                return self._step(model, state, dt, old, device)
        return self._step(model, state, dt, old, None)

    def _step(self, model: Model | _DeviceModel, state: Any, dt: float,
              old: Any, device: _StageDevice | None) -> Trial:
        host = cast(Model, model)
        initial = velocity = model.vector(state) if old is None else old
        velocities = [initial]  # Complete velocity history is only needed on the host path.
        linear: list[Any] = []
        linear_velocity: Any
        scalars = [state.r if device is None else device.scalar]
        stages: list[Stage] = []
        deferred: list[Any] = []
        if device is None:
            momentum = stage_momentum(host)
            nonlinear = [momentum.nonlinear_with_lifting(initial)]
            forces = [momentum.force(state.t+C[j]*dt) for j in range(4)]
            check_stage = getattr(model, 'fused_stage_check', None)
        else:
            nonlinear = [device.nonlinear(initial)]
        for i in range(4):
            weights = DHAT[i, :i+1]
            if device is None:
                adv_terms, lifting = _convection_terms(weights, nonlinear)
                convection = model.combine(*adv_terms)
                force = momentum.force_term(weights, forces[:i+1], dt)
                previous = momentum.mass(velocity)
            else:
                adv_terms = [(weight, field) for weight, (field, _) in zip(weights, nonlinear)]
                # Do not coerce the lifting pairing to a host scalar.
                lifting = sum(weight*value for weight, (_, value) in zip(weights, nonlinear))
                force = device.force_term(weights, dt)
                previous = velocity
            rhs_terms = ((1., previous), force, *[(-model.nu*dt*D[i,j], linear[j]) for j in range(i)])
            predictor = scalars[-1]
            scalar_rhs = predictor-self.gamma*dt*sum(D[i,j]*scalars[j+1] for j in range(i))
            d = 1+self.gamma*dt*D[i,i]
            shift = model.nu*dt*D[i,i]
            if device is None:
                rhs = model.combine(*rhs_terms)
                solved = momentum.solve_columns([rhs, convection], mass=1., viscosity=shift)
                v, w = solved[0].velocity, solved[1].velocity
                p, q = solved[0].pressure, solved[1].pressure
                alpha, beta = momentum.pair_responses(convection, v, w)
                alpha += lifting
                if beta < 0. and beta < _negative_response_limit(momentum.cauchy_scale(convection, w)):
                    raise RuntimeError('Negative Stokes response energy')
                scalar_update = solve_scalar_stage(predictor, dt, d, scalar_rhs, alpha, max(beta, 0.), order=3)
                r, factor, coupling = scalar_update.r, scalar_update.factor, scalar_update.coupling
            else:
                packed = device.pack_loads(rhs_terms, adv_terms)
                del rhs_terms, adv_terms, previous, velocity
                if i == 3:
                    # The last two loads now own all needed information from
                    # earlier Laplacians and nonlinear fields.
                    linear.clear()
                    nonlinear.clear()
                    del linear_velocity
                responses = device.solve_stage(packed, shift=shift)
                del packed
                v, w, p, q = responses.v, responses.w, responses.p, responses.q
                correction = device.correct(predictor, dt, d, scalar_rhs, responses, lifting)
                loads = responses.loads
                del responses
                r, factor, coupling = correction.r, correction.factor, correction.coupling
            response = dt*coupling
            velocity = model.combine((1., v), (-response, w))
            if device is not None:
                # Release the batched velocity before allocating stage pressure.
                del v, w
            pressure = model.combine((1/dt, p), (-coupling, q))
            if device is not None:
                del p, q
            if device is None:
                work = momentum.pair(convection, velocity)+lifting
                scalar_residual = _scalar_residual(d, r, scalar_rhs, dt, factor, work)
                checked = None if check_stage is None else check_stage(
                    velocity, pressure, rhs, convection, shift=shift, dt=dt, response=response,
                )
                if checked is None:
                    linear_velocity, residual = momentum.stage_linear_residual(
                        velocity, pressure, rhs, convection, shift=shift, dt=dt, response=response,
                        keep_linear=i < 3,
                    )
                    physical_divergence, continuity = stage_divergences(host, velocity)
                    vmax = host.max_abs(velocity)
                else:
                    linear_velocity, residual, continuity, vmax = checked
                    physical_divergence = continuity
                if not np.isfinite([residual, scalar_residual, continuity]).all() or residual > _STAGE_TOLERANCE \
                        or scalar_residual > _STAGE_TOLERANCE or continuity > _STAGE_TOLERANCE*(1+vmax):
                    raise RuntimeError(f'SAV stage residuals {residual}, {scalar_residual}, divergence {continuity}')
                stages.append(scalar_update.record(host.stage(pressure, residual, physical_divergence, r,
                                              scalar_residual=scalar_residual, continuity_residual=continuity)))
            else:
                work = device.work(loads.convection, velocity, lifting)
                scalar_residual = _scalar_residual(d, r, scalar_rhs, dt, factor, work)
                linear_velocity, pending = device.check(
                    velocity, pressure, loads, predictor, correction, scalar_residual,
                    shift=shift, dt=dt, response=response,
                )
                deferred.append(pending)
                del loads
            if device is None:
                velocities.append(velocity)
            elif i == 0:
                embedded = velocity
            elif i == 1:
                # Stage 1's velocity has had its last RHS use. It can hold
                # the embedded sum; stage 2 is now the previous velocity.
                w0, w1, w2, _ = _EMBEDDED_WEIGHTS
                device.combine_into(embedded, (w0, initial), (w1, embedded), (w2, velocity))
            elif i == 2:
                device.combine_into(embedded, (1., embedded), (_EMBEDDED_WEIGHTS[3], velocity))
            scalars.append(r)
            if i < 3:
                linear.append(linear_velocity)
                nonlinear.append(momentum.nonlinear_with_lifting(velocity) if device is None
                                 else device.nonlinear(velocity))
        if device is not None:
            return device.finish(state.t+dt, velocity, scalars[-1], embedded, linear_velocity, deferred)
        return Trial(model.state(state.t+dt, velocity, scalars[-1]), stages, embedded_velocity(model, velocities))
