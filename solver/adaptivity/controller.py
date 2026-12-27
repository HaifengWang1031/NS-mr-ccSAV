"""Adaptive embedded SDIRK integration and accepted-node publication."""
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter, process_time
from typing import Any, Literal, TypeVar

import numpy as np

from ..core import Scheme
from ..integrate import Result, _notify_accepted, _observe
from ..model import EvolutionModel
from ._schedule import OutputSchedule
from ._trial import Attempt, AttemptRecord, CFLControl, ScalarControl, TrialEvaluator, TrialPolicy
from .control import AdaptiveContinuation, IController, PIController, ScalarAmplitudeControl, ScalarErrorControl

# Keep legacy imports from solver.adaptivity.controller valid.
__all__ = ['AdaptiveContinuation', 'AdaptiveResult', 'IController', 'PIController',
           'ScalarAmplitudeControl', 'ScalarErrorControl', 'integrate_adaptive']

_ModelT = TypeVar('_ModelT', bound=EvolutionModel)


@dataclass
class AdaptiveResult(Result):
    """Result plus one record per trial, including rejected trials."""
    attempts: list[AttemptRecord] = field(default_factory=list)
    accepted_steps: int = 0
    attempted_steps: int = 0
    continuation: AdaptiveContinuation | None = None

    def _record_attempt(self, record: AttemptRecord, retain: bool) -> None:
        self.attempted_steps += 1
        if retain:
            self.attempts.append(record)
        else:
            self.attempts[:] = [record]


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


def _commit(result: AdaptiveResult, attempt: Attempt, initial: AdaptiveContinuation,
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


@dataclass(frozen=True, kw_only=True)
class _Observers:
    """An attempt is visible before commit. All other callbacks see a complete node."""

    on_attempt: Callable[[AttemptRecord], None] | None
    on_accept: Callable[[Any], None] | None
    progress: Callable[[int, float, float], None] | None
    on_advance: Callable[[AdaptiveResult], None] | None
    pause_requested: Callable[[], bool] | None

    def before_commit(self, result: AdaptiveResult, record: AttemptRecord) -> None:
        if self.on_attempt is not None:
            _observe(result, 'Trial observer', self.on_attempt, record)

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
                       scalar_control: ScalarControl | None = None,
                       min_step_policy: Literal['fail', 'force'] = 'fail',
                       retain_history: bool = True,
                       continuation: AdaptiveContinuation | None = None,
                       on_attempt: Callable[[AttemptRecord], None] | None = None,
                       on_advance: Callable[[AdaptiveResult], None] | None = None,
                       pause_requested: Callable[[], bool] | None = None,
                       end_time: float | None = None,
                       cfl_control: CFLControl | None = None,
                       reuse_accepted_vector: bool = False,
                       ) -> AdaptiveResult:
    """Advance a registered embedded SDIRK pair without committing rejected states.

    Use scheme_info(name).estimator_order (2, 3 or 4). The controller defaults to 3.

    Supply either duration T from initial.t or an absolute end_time, not both.
    Snapshot requests are absolute and map to the nearest accepted node (earlier
    node wins an exact tie). After all accepted-node observers, pause_requested
    may return a natural-node continuation; snapshot requests past it are not emitted.
    The terminal step reaches the specified endpoint exactly and may be below min_step;
    it still passes the same error and stage checks as every other trial.
    With scalar_control, accept max(E_u,E_r)<=1 and take the smaller component
    step proposal. Velocity and scalar use their own orders and PI histories.
    The scalar control explicitly owns its step-law estimator_order.
    A scalar amplitude bound is checked even at a forced step floor. Its step
    factor uses that configured power, which describes the control law rather
    than a local error order.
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

    policy = TrialPolicy(controller=controller, scalar=scalar_control, norm=error_norm,
                         force_floor=min_step_policy == 'force', cfl=cfl_control,
                         reuse_vector=reuse_accepted_vector)
    observers = _Observers(on_attempt=on_attempt, on_accept=on_accept, progress=progress,
                           on_advance=on_advance, pause_requested=pause_requested)
    schedule = OutputSchedule(initial, end, snapshots, strict_snapshots)
    result = AdaptiveResult(initial, [initial.t], [model.diagnostics(initial)])
    evaluator = TrialEvaluator(model, scheme, policy, result.diagnostics[0])
    history = _initial_history(continuation, initial_step, controller, strict_snapshots)
    return _advance(result, evaluator, schedule, history, observers, retain_history=retain_history)


def _advance(result: AdaptiveResult, evaluator: TrialEvaluator[_ModelT], schedule: OutputSchedule,
             start_history: AdaptiveContinuation, observers: _Observers, *, retain_history: bool) -> AdaptiveResult:
    """Retry from the last accepted node until acceptance, pause or failure."""
    controller, end = evaluator.controller, schedule.end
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
                                isinstance(evaluator.scalar, ScalarAmplitudeControl))
        result._record_attempt(record, retain_history)
        observers.before_commit(result, record)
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
