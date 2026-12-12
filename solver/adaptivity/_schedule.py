"""Adaptive step alignment and snapshots. Only accepted nodes enter the sample set."""
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..integrate import Result


@dataclass(frozen=True, slots=True)
class Step:
    size: float
    terminal: bool
    partition: bool = False
    truncated: bool = False


class OutputSchedule:
    """Nearest-node sampling, with optional exact output partitions."""

    def __init__(self, initial: Any, end: float, snapshots: list[float] | None, strict: bool) -> None:
        self.end = end
        self.requests = [] if snapshots is None else list(snapshots)
        if any(not np.isfinite(t) or t < initial.t or t > end for t in self.requests):
            raise ValueError('Snapshot time outside integration interval')
        if strict and self.requests != sorted(set(self.requests)):
            raise ValueError('Strict snapshot times must be distinct and increasing')
        self.best = [(abs(t-initial.t), initial) for t in self.requests]
        self.targets = self.requests if strict else []
        self.index = 0
        self.parts_left = 0
        self.part_size = 0.

    def select(self, time: float, proposal: float, minimum: float) -> Step:
        remaining = self.end - time
        size = min(proposal, remaining)
        if self.index == len(self.targets):
            return Step(size, size == remaining)
        tolerance = 8*np.finfo(float).eps*max(abs(self.end), abs(time), 1.)
        while self.index < len(self.targets):
            distance = self.targets[self.index] - time
            if abs(distance) > tolerance:
                break
            self.index += 1
        else:
            return Step(size, size == remaining)

        if distance < 0:
            raise RuntimeError('Strict snapshot time was crossed')
        if not self.parts_left:
            # Respect the floor at internal targets. Prefer equal substeps to a tiny tail.
            tail = distance - size
            if 0 < tail < minimum and distance/4 >= minimum:
                self.parts_left = 4
            elif 0 < tail < .5*size and distance/2 >= minimum:
                self.parts_left = 2
            else:
                clipped = min(size, distance)
                return Step(clipped, clipped == remaining, truncated=size >= distance)
            self.part_size = distance/self.parts_left
        size = min(self.part_size, distance)
        return Step(size, size == remaining, partition=True)

    def reject(self) -> None:
        # A retry must be allowed to shrink even within an output partition.
        self.parts_left = 0

    def accept(self, state: Any) -> None:
        if self.parts_left:
            self.parts_left -= 1
        if self.index < len(self.targets):
            tolerance = 8*np.finfo(float).eps*max(1., abs(state.t))
            if abs(state.t-self.targets[self.index]) <= tolerance:
                self.index += 1
        for index, request in enumerate(self.requests):
            distance = abs(request-state.t)
            if distance < self.best[index][0]:  # Keep the earlier node on a tie.
                self.best[index] = (distance, state)

    def finish(self, result: Result) -> None:
        for request, (_, state) in zip(self.requests, self.best, strict=True):
            if result.status == 'paused' and request > result.final.t:
                continue
            result.snapshot_requests.append(request)
            result.snapshot_times.append(state.t)
            result.snapshots.append(state)
