"""Four-stage SDIRK3-mr-ccSAV with exactly two frozen scalar corrections per stage."""
from contextlib import AbstractContextManager
from typing import Any, NamedTuple, Protocol, cast

import numpy as np

from ..core import Trial
from ..model import EvolutionModel, Model
from ..momentum import stage_momentum
from ._sav_stage import STAGE_TOLERANCE as _STAGE_TOLERANCE, StageEquation, solve_sav_stage
from .sdirk3 import C, D, DHAT, _EMBEDDED_WEIGHTS, embedded_velocity, known_terms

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


class SDIRK3MRSAV:
    name = 'sdirk3_mrsav'

    def __init__(self, gamma: float = 1.) -> None:
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError('gamma must be finite and nonnegative')
        self.gamma = gamma

    def step(self, model: Model | _DeviceModel, state: Any, dt: float) -> Trial:
        return self.step_from_vector(model, state, dt)

    def step_from_vector(self, model: Model | _DeviceModel, state: Any, dt: float,
                         old: Any = None) -> Trial:
        """Advance using an optional already packed vector of the same input state."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid step size')
        create_device = getattr(model, '_sdirk3_mrsav_device', None)
        device: _StageDevice | None = None if create_device is None else create_device(state)
        if device is not None:
            with device.context:
                return self._step(model, state, dt, old, device)
        return self._step(model, state, dt, old, None)

    def _step(self, model: Model | _DeviceModel, state: Any, dt: float,
              old: Any, device: _StageDevice | None) -> Trial:
        initial = velocity = model.vector(state) if old is None else old
        linear: list[Any] = []
        stages: list[Any] = []
        if device is None:
            momentum = stage_momentum(cast(Model, model))
            nonlinear_at = momentum.nonlinear_with_lifting
            nonlinear = [nonlinear_at(initial)]
            velocities = [initial]
            forces = [momentum.force(state.t + c*dt) for c in C[:4]]
            scalars = [state.r]
        else:
            nonlinear_at = device.nonlinear
            nonlinear = [nonlinear_at(initial)]
            embedded = None
            scalars = [device.scalar]

        for i in range(4):
            predictor = scalars[-1]
            equation = StageEquation(
                dt=dt, shift=model.nu*dt*D[i, i], predictor=predictor,
                scalar_mass=1 + self.gamma*dt*D[i, i],
                scalar_rhs=predictor - self.gamma*dt*sum(D[i, j]*scalars[j+1] for j in range(i)),
            )
            diffusion = tuple((-model.nu*dt*D[i, j], linear[j]) for j in range(i))
            if device is None:
                convection, force, lifting = known_terms(momentum, nonlinear, forces, i, dt)
                rhs = model.combine((1., momentum.mass(velocity)), force, *diffusion)
                velocity, stage, linear_velocity = solve_sav_stage(
                    momentum, equation, rhs, convection, lifting, order=3, keep_linear=i < 3,
                )
                velocities.append(velocity)
                scalars.append(stage.r)
            else:
                packed, work = _pack_device(device, velocity, diffusion, nonlinear, DHAT[i, :i+1], dt)
                del velocity, diffusion
                if i == 3:
                    # The final loads own all information needed from earlier fields.
                    linear.clear()
                    nonlinear.clear()
                velocity, r, stage, linear_velocity = _solve_device(model, device, equation, packed, work)
                del packed
                embedded = _update_embedded(device, i, initial, embedded, velocity)
                scalars.append(r)
            stages.append(stage)
            if i < 3:
                linear.append(linear_velocity)
                del linear_velocity
                nonlinear.append(nonlinear_at(velocity))

        if device is not None:
            return device.finish(state.t+dt, velocity, scalars[-1], embedded, linear_velocity, stages)
        return Trial(model.state(state.t+dt, velocity, scalars[-1]), stages, embedded_velocity(model, velocities))


def _pack_device(device: _StageDevice, velocity: Any, diffusion: tuple[_Term, ...],
                 nonlinear: list[tuple[Any, Any]], weights: np.ndarray, dt: float) -> tuple[Any, Any]:
    # Keep the weighted lifting work on the device, without a host float conversion.
    convection = [(w, field) for w, (field, _) in zip(weights, nonlinear, strict=True)]
    lifting = sum(w*value for w, (_, value) in zip(weights, nonlinear, strict=True))
    rhs = ((1., velocity), device.force_term(weights, dt), *diffusion)
    return device.pack_loads(rhs, convection), lifting


def _solve_device(model: EvolutionModel, device: _StageDevice, equation: StageEquation,
                  packed: Any, lifting: Any) -> tuple[Any, Any, Any, Any]:
    """Drop each batch of responses before allocating the next large field."""
    solved = device.solve_stage(packed, shift=equation.shift)
    update = device.correct(equation.predictor, equation.dt, equation.scalar_mass,
                            equation.scalar_rhs, solved, lifting)
    velocity = equation.velocity(model, solved.v, solved.w, update.coupling)
    loads, p, q = solved.loads, solved.p, solved.q
    del solved
    pressure = equation.pressure(model, p, q, update.coupling)
    del p, q
    work = device.work(loads.convection, velocity, lifting)
    scalar = equation.scalar_residual(update.r, update.factor, work)
    linear, pending = device.check(velocity, pressure, loads, equation.predictor, update, scalar,
                                   shift=equation.shift, dt=equation.dt, response=equation.dt*update.coupling)
    return velocity, update.r, pending, linear


def _update_embedded(device: _StageDevice, i: int, initial: Any, embedded: Any, velocity: Any) -> Any:
    """Reuse the first stage's buffer after its last RHS use at stage two."""
    w0, w1, w2, w3 = _EMBEDDED_WEIGHTS
    if i == 0:
        return velocity
    if i == 1:
        device.combine_into(embedded, (w0, initial), (w1, embedded), (w2, velocity))
    elif i == 2:
        device.combine_into(embedded, (1., embedded), (w3, velocity))
    return embedded
