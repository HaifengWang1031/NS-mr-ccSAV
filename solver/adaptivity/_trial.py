"""Evaluate one tentative step. Only acceptance replaces cached state and rates."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Generic, TypeVar

import numpy as np

from ..core import Scheme, Trial
from ..model import EvolutionModel, _finite_velocity
from ._schedule import OutputSchedule, Step
from .control import AdaptiveContinuation, IController, ScalarAmplitudeControl, ScalarErrorControl

_ModelT = TypeVar('_ModelT', bound=EvolutionModel)
type AttemptRecord = dict[str, float | bool | str]
type CFLControl = tuple[float, Callable[[dict[str, float]], float]]
type ScalarControl = ScalarErrorControl | ScalarAmplitudeControl


@dataclass(frozen=True, slots=True, kw_only=True)
class TrialPolicy:
    """Settings shared by all attempts in a run, including retries."""
    controller: IController
    scalar: ScalarControl | None
    norm: Callable[[Any], float] | None
    force_floor: bool
    cfl: CFLControl | None
    reuse_vector: bool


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
class Attempt:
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

    def measure(self, old_r: float, control: ScalarControl | None,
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
               elapsed: float, cpu: float, amplitude: bool) -> AttemptRecord:
        def previous(value: float | None) -> float:
            return float('nan') if value is None else value

        record: AttemptRecord = {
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


class TrialEvaluator(Generic[_ModelT]):
    """Evaluate a trial against a fixed accepted node. Only commit updates the cached fields."""

    def __init__(self, model: _ModelT, scheme: Scheme[_ModelT], policy: TrialPolicy,
                 initial_diagnostic: dict[str, float]) -> None:
        self.model, self.scheme = model, scheme
        self.controller, self.scalar = policy.controller, policy.scalar
        self.scalar_controller = replace(
            self.controller, estimator_order=self.scalar.estimator_order
        ) if self.scalar is not None else None
        self.norm, self.force_floor = policy.norm, policy.force_floor
        self.rate: Callable[[dict[str, float]], float] | None
        self.limit, self.rate = policy.cfl if policy.cfl is not None else (float('inf'), None)
        self.accepted_rate = 0.
        if self.rate is not None:
            if not isfinite(self.limit) or self.limit <= 0:
                raise ValueError('CFL limit must be finite and positive')
            self.accepted_rate = self.rate(initial_diagnostic)
            if not isfinite(self.accepted_rate) or self.accepted_rate < 0:
                raise ValueError('Characteristic rate must be finite and nonnegative')
        self.accepted_vector: Any = None
        self.step_from_vector = getattr(scheme, 'step_from_vector', None) if policy.reuse_vector else None
        self.diagnostics_from_vector = getattr(model, 'diagnostics_from_vector', None) if policy.reuse_vector else None
        if policy.reuse_vector and (self.step_from_vector is None or self.diagnostics_from_vector is None):
            raise ValueError('Accepted-vector reuse requires step_from_vector and diagnostics_from_vector')

    def evaluate(self, state: Any, step: Step, end: float, history: AdaptiveContinuation) -> Attempt:
        attempt = Attempt(step)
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

    def _advance(self, state: Any, attempt: Attempt, end: float) -> None:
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

    def _check_diagnostics(self, attempt: Attempt) -> None:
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

    def _factor(self, attempt: Attempt, history: AdaptiveContinuation) -> float:
        velocity, scalar = self.controller, self.scalar_controller
        if not attempt.reason:
            factor = velocity.accepted_factor(attempt.error_u, history.previous_u)
            if scalar is not None:
                factor = min(factor, scalar.accepted_factor(attempt.error_r, history.previous_r))
            return factor

        # Rejection uses only the present I estimate, even for a PI controller.
        # Keep the overall cap in this central expression so every component is
        # bounded by the same 0.8 retry limit.
        factors = [.8, IController.accepted_factor(velocity, attempt.error_u, None)]
        if scalar is not None:
            error_r = attempt.error_r if isfinite(attempt.error_r) else float('inf')
            factors.append(IController.accepted_factor(scalar, error_r, None))
        if attempt.reason == 'cfl_exceeded' and attempt.cfl is not None:
            factors.append(velocity.safety*(self.limit/attempt.cfl))
        return min(factors)

    def retry(self, attempt: Attempt, rejections: int) -> float | None:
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

    def accept(self, attempt: Attempt, schedule: OutputSchedule) -> float:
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
