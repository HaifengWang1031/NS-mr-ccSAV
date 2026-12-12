"""Common fixed/prescribed-step driver, bounded state storage and failure prefixes."""

from dataclasses import dataclass, field
from time import perf_counter, process_time
from collections.abc import Callable
from typing import Any, TypeVar
import numpy as np
from .core import Stage, Scheme, Trial, stage_diagnostics
from .mac.grid import Array
from .model import EvolutionModel, _finite_velocity
from .schedule import schedule_nodes, nearest_node_indices

_ModelT = TypeVar('_ModelT', bound=EvolutionModel)


@dataclass
class Result:
    final: Any
    times: list[float]
    diagnostics: list[dict[str, float]]
    stages: list[list[dict]] = field(default_factory=list)
    final_stages: list[Stage] = field(default_factory=list)
    snapshot_requests: list[float] = field(default_factory=list)
    snapshot_times: list[float] = field(default_factory=list)
    snapshots: list[Any] = field(default_factory=list)
    status: str = 'complete'
    error: str = ''
    seconds: float = 0.0
    observer_cpu_seconds: float = 0.0
    observer_wall_seconds: float = 0.0

    def _record_accepted(self, trial: Trial, diagnostic: dict[str, float], *, retain: bool) -> None:
        """Keep full fields only for the latest step and explicitly selected snapshots."""
        self.final = trial.state
        self.final_stages = trial.stages
        stages = [stage_diagnostics(stage) for stage in trial.stages]
        if retain:
            self.times.append(trial.state.t)
            self.diagnostics.append(diagnostic)
            self.stages.append(stages)
        else:
            self.times[1:] = [trial.state.t]
            self.diagnostics[:] = [diagnostic]
            self.stages[:] = [stages]


def _observe(result: Result, label: str, callback: Callable[..., Any], *args: Any) -> Any:
    """Observer failure keeps the most recently committed state and continuation."""
    wall, cpu = perf_counter(), process_time()
    try:
        return callback(*args)
    except Exception as exc:
        result.status, result.error = 'failed', f'{label} failed: {type(exc).__name__}: {exc}'
    finally:
        result.observer_cpu_seconds += process_time() - cpu
        result.observer_wall_seconds += perf_counter() - wall


def _notify_accepted(
    result: Result,
    index: int,
    start: float,
    on_accept: Callable[[Any], None] | None,
    progress: Callable[[int, float, float], None] | None,
) -> None:
    if on_accept is not None:
        _observe(result, 'Accepted-state observer', on_accept, result.final)
    if progress is not None and result.status != 'failed':
        # Progress reporting remains part of elapsed integration time.
        try:
            progress(index, result.final.t, perf_counter() - start - result.observer_wall_seconds)
        except Exception as exc:
            result.status, result.error = 'failed', f'Progress callback failed: {type(exc).__name__}: {exc}'


def step_sizes(T: float, *, dt: float | None = None, steps: list[float] | None = None) -> Array:
    if not np.isfinite(T) or T <= 0:
        raise ValueError('T must be positive')
    if (dt is None) == (steps is None):
        raise ValueError('Specify exactly one of dt or steps')
    if steps is not None:
        sequence = np.asarray(steps, dtype=float)
        if sequence.ndim != 1 or sequence.size == 0 or not np.isfinite(sequence).all() or np.any(sequence <= 0):
            raise ValueError('Steps must be finite and positive')
        if not np.isclose(np.sum(sequence), T, rtol=1e-12, atol=1e-14 * T):
            raise ValueError('Prescribed steps must sum to T')
        return sequence
    assert dt is not None
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive')
    ratio = T / dt
    nearest = round(ratio)
    if nearest > 0 and abs(ratio - nearest) <= 1e-12 * max(1, ratio):
        return np.full(nearest, dt)
    count = int(np.floor(ratio))
    return np.r_[np.full(count, dt), T - count * dt]


def integrate(
    model: _ModelT,
    scheme: Scheme[_ModelT],
    initial: Any,
    steps: list[float] | Array,
    snapshots: list[float] | None = None,
    progress: Callable[[int, float, float], None] | None = None,
    *,
    on_accept: Callable[[Any], None] | None = None,
) -> Result:
    sequence = np.asarray(steps, dtype=float)
    if sequence.ndim != 1 or sequence.size == 0 or np.any(sequence <= 0) or not np.isfinite(sequence).all():
        raise ValueError('Invalid step sequence')
    nodes = schedule_nodes(initial.t, sequence)
    requests = [] if snapshots is None else list(snapshots)
    if any(not np.isfinite(t) or t < initial.t or t > nodes[-1] + 1e-12 for t in requests):
        raise ValueError('Snapshot time outside integration interval')
    indices = nearest_node_indices(nodes, requests)
    kept: dict[int, Any] = {}
    if 0 in indices:
        kept[0] = initial
    result = Result(initial, [initial.t], [model.diagnostics(initial)])
    start = perf_counter()
    for k, dt in enumerate(sequence, start=1):
        try:
            trial = scheme.step(model, result.final, float(dt))
            if not _finite_velocity(model, model.vector(trial.state)) or not np.isfinite(trial.state.r):
                raise FloatingPointError('Nonfinite trial state')
            diagnostic = model.diagnostics(trial.state)
            if not all(np.isfinite(v) for v in diagnostic.values()):
                raise FloatingPointError('Nonfinite diagnostic')
            result._record_accepted(trial, diagnostic, retain=True)
            if k in indices:
                kept[k] = trial.state
            _notify_accepted(result, k, start, on_accept, progress)
            if result.status == 'failed':
                break
        except Exception as error:
            result.status = 'failed'
            result.error = f'{type(error).__name__}: {error}'
            break
    for request, index in zip(requests, indices):
        if index in kept:
            result.snapshot_requests.append(request)
            result.snapshot_times.append(kept[index].t)
            result.snapshots.append(kept[index])
    result.seconds = perf_counter() - start - result.observer_wall_seconds
    return result
