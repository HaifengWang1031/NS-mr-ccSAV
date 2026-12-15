"""Opaque resident vectors and checked responses. No CUDA import on a CPU checkout."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp


@dataclass(frozen=True, slots=True)
class DeviceState:
    """Only the creating model can interpret the packed field."""

    t: float
    r: float  # Host mirror used by adaptive control.
    velocity: cp.ndarray
    scalar: cp.ndarray
    owner: object


@dataclass(frozen=True, slots=True)
class LegendreState(DeviceState):
    physical_divergence: float | None = None


@dataclass(slots=True)
class DeviceSolution:
    velocity: cp.ndarray
    pressure: cp.ndarray
    residual: float
    divergence_inf: float
