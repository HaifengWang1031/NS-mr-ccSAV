"""Opt-in RAM output for the adaptive CUDA MAC runner."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from solver.adaptivity import AdaptiveResult
    from solver.core import State

    from .model import CudaMAC


class HostHistory:
    """Use as ``integrate_adaptive(..., on_advance=history, retain_history=False)``.

    Do not pass device ``snapshots`` to the integrator when keeping RAM history.
    Retains the last ``capacity`` sampled velocities on the host, sampling every
    ``every`` accepted steps. Moves the latest accepted stage pressures into
    NumPy arrays in ``result.final_stages``; older pressures are not retained.
    Keep the observer alive to access its snapshots; nothing is written to disk.
    """

    def __init__(self, model: CudaMAC, *, every: int, capacity: int) -> None:
        if type(every) is not int or every < 1 or type(capacity) is not int or capacity < 1:
            raise ValueError('every and capacity must be positive integers')
        self._model = model
        self._every = every
        self._snapshots: deque[State] = deque(maxlen=capacity)

    @property
    def snapshots(self) -> tuple[State, ...]:
        """Current oldest-to-newest velocity snapshots, with their actual times."""
        return tuple(self._snapshots)

    def __call__(self, result: AdaptiveResult) -> None:
        result.final_stages = [replace(stage, pressure=self._model.download_stage_pressure(stage))
                               for stage in result.final_stages]
        if result.accepted_steps % self._every == 0:
            self._snapshots.append(self._model.download_state(result.final))
