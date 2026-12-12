"""Embedded SDIRK2(1) and SDIRK3(2) trials, I/PI control and accepted history."""
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import isfinite
from time import perf_counter, process_time
from typing import Any, Generic, Literal, TypeVar

import numpy as np

from ..core import Scheme, Trial
from ..integrate import Result, _notify_accepted, _observe
from ..model import EvolutionModel, _finite_velocity
from ._schedule import OutputSchedule, Step

_ModelT = TypeVar('_ModelT', bound=EvolutionModel)


@dataclass(frozen=True)
class IController:
    atol: float = 1e-8
    rtol: float = 1e-4
    safety: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 2.0
    min_step: float = 1e-10
    max_step: float = float('inf')
    max_rejections: int = 12
    max_steps: int = 1_000_000
    estimator_order: int = 3

    def __post_init__(self) -> None:
        if not np.isfinite([self.atol, self.rtol, self.safety, self.min_factor,
                            self.max_factor, self.min_step]).all():
            raise ValueError('Controller parameters must be finite')
        if self.atol < 0 or self.rtol < 0 or self.atol + self.rtol == 0:
            raise ValueError('At least one tolerance must be positive')
        if not (0 < self.safety < 1 and 0 < self.min_factor < 1 < self.max_factor):
            raise ValueError('Invalid I-controller factors')
        if self.min_step <= 0 or np.isnan(self.max_step) or self.max_step < self.min_step:
            raise ValueError('Invalid step bounds')
        if self.max_rejections < 0 or self.max_steps <= 0:
            raise ValueError('Invalid trial limits')
        if type(self.estimator_order) is not int or self.estimator_order < 2:
            raise ValueError('Invalid estimator order')

    def accepted_factor(self, error: float, previous_error: float | None) -> float:
        """Local I estimate, also used by PI until an accepted error is available."""
        if error == 0:
            return self.max_factor
        return float(np.clip(self.safety*error**(-1/self.estimator_order),
                             self.min_factor, self.max_factor))


@dataclass(frozen=True)
class PIController(IController):
    proportional: float = 0.7
    integral: float = 0.4
    error_floor: float = 1e-14

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite([self.proportional, self.integral, self.error_floor]).all() \
                or self.proportional <= self.integral or self.integral < 0 \
                or not 0 < self.error_floor < 1:
            raise ValueError('Invalid PI-controller parameters')

    def accepted_factor(self, error: float, previous_error: float | None) -> float:
        if previous_error is None:
            return super().accepted_factor(error, previous_error)
        current = max(error, self.error_floor)
        previous = max(previous_error, self.error_floor)
        factor = self.safety * current**(-self.proportional/self.estimator_order) \
                 * previous**(self.integral/self.estimator_order)
        return float(np.clip(factor, self.min_factor, self.max_factor))


@dataclass(frozen=True)
class ScalarErrorControl:
    """Local defect against r'=-gamma*r, scaled by a fixed absolute tolerance.

    This controls the first-order auxiliary update, whose local defect is O(h^2).
    It does not impose an absolute bound on the accumulated scalar error |r|.
    """
    atol: float
    gamma: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.atol, self.gamma]).all() or self.atol <= 0 \
                or self.gamma < 0:
            raise ValueError('Invalid scalar error controls')

    def defect(self, old_r: float, trial_r: float, step: float) -> float:
        return float(trial_r-np.exp(-self.gamma*step)*old_r)


@dataclass(frozen=True)
class ScalarAmplitudeControl:
    """Bound the absolute trial endpoint scalar, not its local defect."""
    atol: float

    def __post_init__(self) -> None:
        if not isfinite(self.atol) or self.atol <= 0:
            raise ValueError('Scalar amplitude tolerance must be finite and positive')


@dataclass(frozen=True)
class AdaptiveContinuation:
    """Natural-node restart data; no accepted PI component is reset on restart."""
    step: float
    previous_error: float | None = None
    previous_u: float | None = None
    previous_r: float | None = None
    accepted_steps: int = 0
    attempted_steps: int = 0


@dataclass
class AdaptiveResult(Result):
    """Result plus one record per trial, including rejected trials."""
    attempts: list[dict[str, float | bool | str]] = field(default_factory=list)
    accepted_steps: int = 0
    attempted_steps: int = 0
    continuation: AdaptiveContinuation | None = None


def _error(model: EvolutionModel, old: Any, high: Any, low: Any, controller: IController,
           error_norm: Callable[[Any], float] | None) -> float:
    difference = model.combine((1., high), (-1., low))
    squared = (error_norm(difference)**2 if error_norm is not None else
               model.inner(difference, difference))
    old_squared = (error_norm(old)**2 if error_norm is not None else model.inner(old, old))
    high_squared = (error_norm(high)**2 if error_norm is not None else model.inner(high, high))
    if not np.isfinite([squared, old_squared, high_squared]).all() or min(
            squared, old_squared, high_squared) < 0:
        return float('inf')
    scale = controller.atol + controller.rtol * max(np.sqrt(old_squared), np.sqrt(high_squared))
    # A relative-only tolerance is undefined for two zero fields. Reject with
    # the controller's finite shrink factor, never pass NaN as the next step.
    if scale == 0.:
        return float('inf')
    return float(np.sqrt(squared) / scale)


@dataclass(slots=True)
class _Attempt:
    """Tentative fields and error indicators, never part of the accepted PI history."""
    step: Step
    trial: Trial | None = None
    vector: Any = None
    diagnostic: dict[str, float] | None = None
    error: float = float('inf')
    error_u: float = float('inf')
    error_r: float = float('nan')
    scalar_defect: float = float('nan')
    cfl: float | None = None
    rate: float = 0.
    reason: str = ''
    factor: float = 1.

    def measure(self, old_r: float, control: ScalarErrorControl | ScalarAmplitudeControl | None,
                force_floor: bool) -> None:
        assert self.trial is not None
        endpoint = self.trial.state.r
        self.error = self.error_u
        if isinstance(control, ScalarErrorControl):
            self.scalar_defect = control.defect(old_r, endpoint, self.step.size)
            self.error_r = abs(self.scalar_defect)/control.atol
        elif control is not None:
            self.error_r = abs(endpoint)/control.atol
        if control is not None:
            self.error = max(self.error_u, self.error_r) if isfinite(self.error_r) else float('inf')

        amplitude_exceeded = isinstance(control, ScalarAmplitudeControl) and self.error_r > 1.
        if not isfinite(self.error):
            self.reason = 'nonfinite_error'
        elif self.error > 1. and (not force_floor or amplitude_exceeded):
            self.reason = 'error_exceeded'

    def record(self, time: float, history: AdaptiveContinuation, controller: IController,
               elapsed: float, cpu: float, amplitude: bool) -> dict[str, float | bool | str]:
        def previous(value: float | None) -> float:
            return float('nan') if value is None else value

        record: dict[str, float | bool | str] = {
            't': float(time), 'step': float(self.step.size), 'error': float(self.error),
            'accepted': not self.reason, 'error_u': float(self.error_u), 'error_r': float(self.error_r),
            'scalar_defect': float(self.scalar_defect), 'reason': self.reason, 'factor': float(self.factor),
            'boundary_partition': self.step.partition, 'output_truncated': self.step.truncated,
            'previous_accepted_error': previous(history.previous_error),
            'previous_accepted_error_u': previous(history.previous_u),
            'previous_accepted_error_r': previous(history.previous_r),
            'controller': type(controller).__name__, 'elapsed_seconds': elapsed, 'cpu_seconds': cpu,
        }
        if amplitude:
            record['trial_r'] = float('nan') if self.trial is None else float(self.trial.state.r)
        if self.cfl is not None:
            record['cfl'] = self.cfl
        return record


class _TrialEvaluator(Generic[_ModelT]):
    """Evaluate a trial against a fixed accepted node. Only commit updates the cached fields."""

    def __init__(self, model: _ModelT, scheme: Scheme[_ModelT], controller: IController,
                 scalar: ScalarErrorControl | ScalarAmplitudeControl | None,
                 norm: Callable[[Any], float] | None, force_floor: bool,
                 cfl: tuple[float, Callable[[dict[str, float]], float]] | None,
                 initial_diagnostic: dict[str, float], reuse_vector: bool) -> None:
        self.model, self.scheme = model, scheme
        self.controller, self.scalar = controller, scalar
        self.scalar_controller = replace(controller, estimator_order=2) if scalar is not None else None
        self.norm, self.force_floor = norm, force_floor
        self.rate: Callable[[dict[str, float]], float] | None
        self.limit, self.rate = cfl if cfl is not None else (float('inf'), None)
        self.accepted_rate = 0.
        if self.rate is not None:
            if not isfinite(self.limit) or self.limit <= 0:
                raise ValueError('CFL limit must be finite and positive')
            self.accepted_rate = self.rate(initial_diagnostic)
            if not isfinite(self.accepted_rate) or self.accepted_rate < 0:
                raise ValueError('Characteristic rate must be finite and nonnegative')
        self.accepted_vector: Any = None
        self.step_from_vector = getattr(scheme, 'step_from_vector', None) if reuse_vector else None
        self.diagnostics_from_vector = getattr(model, 'diagnostics_from_vector', None) if reuse_vector else None
        if reuse_vector and (self.step_from_vector is None or self.diagnostics_from_vector is None):
            raise ValueError('Accepted-vector reuse requires step_from_vector and diagnostics_from_vector')

    def evaluate(self, state: Any, step: Step, end: float, history: AdaptiveContinuation) -> _Attempt:
        attempt = _Attempt(step)
        try:
            self._advance(state, attempt, end)
            floor = self.force_floor and step.size == self.controller.min_step
            attempt.measure(state.r, self.scalar, floor)
            if not attempt.reason:
                self._check_diagnostics(attempt)
        except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            attempt.reason = f'{type(exc).__name__}: {exc}'
        attempt.factor = self._factor(attempt, history)
        return attempt

    def _advance(self, state: Any, attempt: _Attempt, end: float) -> None:
        model, step = self.model, attempt.step
        if self.step_from_vector is None:
            trial = self.scheme.step(model, state, step.size)
        else:
            if self.accepted_vector is None:
                self.accepted_vector = model.vector(state)
            trial = self.step_from_vector(model, state, step.size, self.accepted_vector)
        attempt.trial = trial
        if trial.embedded_velocity is None:
            raise ValueError('Scheme does not provide an embedded velocity')
        high = model.vector(trial.state)
        if step.terminal:
            trial.state = model.state(end, high, trial.state.r)
        if (not _finite_velocity(model, high) or not _finite_velocity(model, trial.embedded_velocity)
                or not np.isfinite(trial.state.r)):
            raise FloatingPointError('Nonfinite trial state')
        old = model.vector(state) if self.step_from_vector is None else self.accepted_vector
        attempt.error_u = _error(model, old, high, trial.embedded_velocity, self.controller, self.norm)
        if self.step_from_vector is not None and not step.terminal:
            attempt.vector = high

    def _check_diagnostics(self, attempt: _Attempt) -> None:
        assert attempt.trial is not None
        state = attempt.trial.state
        if attempt.step.terminal or self.diagnostics_from_vector is None:
            diagnostic = self.model.diagnostics(state)
        else:
            diagnostic = self.diagnostics_from_vector(state, attempt.vector)
        if not all(np.isfinite(value) for value in diagnostic.values()):
            raise FloatingPointError('Nonfinite diagnostic')
        attempt.diagnostic = diagnostic
        if self.rate is not None:
            attempt.rate = self.rate(diagnostic)
            if not isfinite(attempt.rate) or attempt.rate < 0:
                raise FloatingPointError('Invalid trial characteristic rate')
            attempt.cfl = attempt.step.size*max(self.accepted_rate, attempt.rate)
            if attempt.cfl > self.limit:
                attempt.reason = 'cfl_exceeded'

    def _factor(self, attempt: _Attempt, history: AdaptiveContinuation) -> float:
        velocity, scalar = self.controller, self.scalar_controller
        if not attempt.reason:
            factor = velocity.accepted_factor(attempt.error_u, history.previous_u)
            if scalar is not None:
                factor = min(factor, scalar.accepted_factor(attempt.error_r, history.previous_r))
            return factor

        # Rejection uses only the present I estimate, even for a PI controller.
        factor = min(IController.accepted_factor(velocity, attempt.error_u, None), .8)
        if scalar is not None:
            error_r = attempt.error_r if isfinite(attempt.error_r) else float('inf')
            factor = min(factor, IController.accepted_factor(scalar, error_r, None))
        if attempt.reason == 'cfl_exceeded' and attempt.cfl is not None:
            factor = min(factor, velocity.safety*(self.limit/attempt.cfl))
        return factor

    def retry(self, attempt: _Attempt, rejections: int) -> float | None:
        if rejections > self.controller.max_rejections:
            return None
        step = attempt.step
        proposal = step.size*attempt.factor
        minimum = self.controller.min_step
        if proposal >= minimum:
            return proposal
        if self.force_floor and step.size > minimum and not step.terminal:
            return minimum
        return None

    def accept(self, attempt: _Attempt, schedule: OutputSchedule) -> float:
        """Cache only accepted data and propose the next step."""
        assert attempt.trial is not None
        schedule.accept(attempt.trial.state)
        self.accepted_vector = attempt.vector
        self.accepted_rate = attempt.rate
        if schedule.parts_left:
            return schedule.part_size
        control = self.controller
        proposal = min(attempt.step.size*attempt.factor, control.max_step)
        if self.accepted_rate > 0:
            proposal = min(proposal, control.safety*self.limit/self.accepted_rate)
        return max(proposal, control.min_step) if self.force_floor else proposal


def _initial_history(continuation: AdaptiveContinuation | None, step: float, controller: IController,
                     strict_snapshots: bool) -> AdaptiveContinuation:
    if continuation is None:
        return AdaptiveContinuation(min(step, controller.max_step))
    if strict_snapshots:
        raise ValueError('Continuation supports natural nodes, not strict snapshot partitions')
    if not isfinite(continuation.step) or not 0 < continuation.step <= controller.max_step:
        raise ValueError('Invalid continuation step')
    errors = (continuation.previous_error, continuation.previous_u, continuation.previous_r)
    if (any(not isfinite(v) or v < 0 for v in errors if v is not None)
            or continuation.accepted_steps < 0 or continuation.attempted_steps < continuation.accepted_steps):
        raise ValueError('Invalid continuation history')
    return continuation


def _commit(result: AdaptiveResult, attempt: _Attempt, initial: AdaptiveContinuation,
            proposal: float, retain: bool) -> AdaptiveContinuation:
    """Publish the accepted state, counters and PI history together before any observer."""
    trial = attempt.trial
    assert trial is not None and attempt.diagnostic is not None
    result._record_accepted(trial, attempt.diagnostic, retain=retain)
    result.accepted_steps += 1
    result.continuation = AdaptiveContinuation(
        proposal, attempt.error, attempt.error_u,
        initial.previous_r if np.isnan(attempt.error_r) else attempt.error_r,
        initial.accepted_steps+result.accepted_steps, initial.attempted_steps+result.attempted_steps,
    )
    return result.continuation


@dataclass(frozen=True)
class _Observers:
    on_accept: Callable[[Any], None] | None
    progress: Callable[[int, float, float], None] | None
    on_advance: Callable[[AdaptiveResult], None] | None
    pause_requested: Callable[[], bool] | None

    def after_commit(self, result: AdaptiveResult, start: float, end: float) -> None:
        _notify_accepted(result, result.accepted_steps, start, self.on_accept, self.progress)
        if result.status == 'failed':
            return
        if self.on_advance is not None:
            _observe(result, 'Advance observer', self.on_advance, result)
            if result.status == 'failed':
                return
        if result.final.t < end and self.pause_requested is not None:
            if _observe(result, 'Advance observer', self.pause_requested):
                result.status = 'paused'


def integrate_adaptive(model: _ModelT, scheme: Scheme[_ModelT], initial: Any, T: float | None, initial_step: float,
                       *, controller: IController = IController(),
                       snapshots: list[float] | None = None,
                       error_norm: Callable[[Any], float] | None = None,
                       strict_snapshots: bool = False,
                       progress: Callable[[int, float, float], None] | None = None,
                       on_accept: Callable[[Any], None] | None = None,
                       scalar_control: ScalarErrorControl | ScalarAmplitudeControl | None = None,
                       min_step_policy: Literal['fail', 'force'] = 'fail',
                       retain_history: bool = True,
                       continuation: AdaptiveContinuation | None = None,
                       on_attempt: Callable[[dict[str, float | bool | str]], None] | None = None,
                       on_advance: Callable[[AdaptiveResult], None] | None = None,
                       pause_requested: Callable[[], bool] | None = None,
                       end_time: float | None = None,
                       cfl_control: tuple[float, Callable[[dict[str, float]], float]] | None = None,
                       reuse_accepted_vector: bool = False,
                       ) -> AdaptiveResult:
    """Advance an embedded SDIRK2 or SDIRK3 pair without committing rejected states.

    Match controller.estimator_order to the scheme (2 or 3). The default is 3.

    Supply either duration T from initial.t or an absolute end_time, not both.
    Snapshot requests are absolute and map to the nearest accepted node (earlier
    node wins an exact tie). After all accepted-node observers, pause_requested
    may return a natural-node continuation; snapshot requests past it are not emitted.
    The terminal step reaches the specified endpoint exactly and may be below min_step;
    it still passes the same error and stage checks as every other trial.
    With scalar_control, accept max(E_u,E_r)<=1 and take the smaller component
    step proposal. Velocity and scalar use their own orders and PI histories.
    A scalar amplitude bound is checked even at a forced step floor. Its step
    factor uses power 2 as a heuristic, not a local error order.
    Optional cfl_control is (positive CFL limit, characteristic rate from diagnostics).
    It rejects h*max(old_rate, trial_rate) above the limit, even at a forced floor,
    and limits the next proposal using the controller safety and accepted rate.
    A trial record includes 'cfl' if the CFL check was reached.
    Packed-vector hooks are opt-in. With reuse_accepted_vector, the scheme and
    observers treat the accepted state and its vector as read-only. Only the
    exact repacked accepted state is cached; a new invocation rebuilds it.
    Explicit force policy clamps ordinary proposals to min_step and permits
    finite over-tolerance trials exactly at that floor. Nonfinite states/errors,
    failed stage solves and diagnostics are still rejected. Shorter terminal
    alignment steps retain their error check; default fail policy is unchanged.
    """
    if min_step_policy not in ('fail', 'force'):
        raise ValueError('Unknown min_step_policy')
    if (T is None) == (end_time is None):
        raise ValueError('Specify exactly one of T or end_time')
    end = initial.t+T if T is not None else end_time
    if end is None or not np.isfinite([end, initial_step, initial.t]).all() \
            or end <= initial.t or initial_step <= 0:
        raise ValueError('The endpoint must be after initial.t and initial_step must be finite and positive')
    if initial_step < controller.min_step:
        raise ValueError('initial_step is below min_step')
    if pause_requested is not None and strict_snapshots:
        raise ValueError('Pause supports natural nodes, not strict snapshot partitions')
    observers = _Observers(on_accept, progress, on_advance, pause_requested)
    schedule = OutputSchedule(initial, end, snapshots, strict_snapshots)
    result = AdaptiveResult(initial, [initial.t], [model.diagnostics(initial)])
    evaluator = _TrialEvaluator(model, scheme, controller, scalar_control, error_norm,
                                min_step_policy == 'force', cfl_control, result.diagnostics[0],
                                reuse_accepted_vector)
    start_history = _initial_history(continuation, initial_step, controller, strict_snapshots)
    history = result.continuation = start_history
    proposal = history.step
    rejections = 0
    start, cpu_start = perf_counter(), process_time()

    while result.final.t < end and result.status == 'complete':
        if history.accepted_steps >= controller.max_steps:
            result.status, result.error = 'failed', 'Maximum accepted steps exceeded'
            break
        try:
            step = schedule.select(result.final.t, proposal, controller.min_step)
        except RuntimeError as exc:
            result.status, result.error = 'failed', str(exc)
            break
        if step.size < controller.min_step and not step.terminal:
            result.status, result.error = 'failed', 'Step below min_step'
            break

        attempt = evaluator.evaluate(result.final, step, end, history)
        record = attempt.record(result.final.t, history, controller,
                                perf_counter()-start-result.observer_wall_seconds,
                                process_time()-cpu_start-result.observer_cpu_seconds,
                                isinstance(scalar_control, ScalarAmplitudeControl))
        result.attempted_steps += 1
        if retain_history:
            result.attempts.append(record)
        else:
            result.attempts[:] = [record]
        if on_attempt is not None:
            _observe(result, 'Trial observer', on_attempt, record)
            if result.status == 'failed':
                break

        if attempt.reason:
            schedule.reject()
            rejections += 1
            retry = evaluator.retry(attempt, rejections)
            if retry is None:
                result.status, result.error = 'failed', attempt.reason
                break
            proposal = retry
            del attempt
            continue

        rejections = 0
        proposal = evaluator.accept(attempt, schedule)
        history = _commit(result, attempt, start_history, proposal, retain_history)
        del attempt
        observers.after_commit(result, start, end)

    schedule.finish(result)
    result.seconds = perf_counter()-start-result.observer_wall_seconds
    return result
