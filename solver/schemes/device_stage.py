"""Resident SAV stage interface shared by the time driver and device backends.

No CUDA imports here. A field may be real, complex or packed in a backend's
own layout. The time method combines it without reading its components.
"""
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, NamedTuple, Protocol

from ..core import Trial
from ..model import EvolutionModel
from ._sav_stage import STAGE_TOLERANCE as STAGE_TOLERANCE
from .sdirk3 import DHAT, C

type WeightedTerm = tuple[float, Any]


class DeviceLoads(NamedTuple):
    """Known momentum RHS, convection load and backend checks for both responses."""

    rhs: Any
    convection: Any
    checks: Any


class DeviceResponses(NamedTuple):
    """Velocity and pressure pairs (v, p) for the RHS and (w, q) for convection."""

    loads: DeviceLoads
    v: Any
    w: Any
    p: Any
    q: Any


class DeviceCorrection(NamedTuple):
    """Two frozen updates, their final factor, coupling and device validity flag."""

    first: Any
    r: Any
    factor: Any
    coupling: Any
    valid: Any


class StageForcing:
    """Forcing history for one resident SDIRK3 trial.

    The sampler receives the stage time and a flag requesting a stable snapshot
    when later stages will reuse it. A constant needs no history or field copy.
    """

    def __init__(self, constant: Any = None, *, sample: Callable[[float, bool], Any] | None = None) -> None:
        if constant is not None and sample is not None:
            raise ValueError('Specify either a constant load or a force sampler')
        self._constant = constant
        self._sample = sample
        self._history: list[Any] = []

    def term(self, model: EvolutionModel, start: float, dt: float, stage: int) -> WeightedTerm:
        weights = DHAT[stage, :stage+1]
        if self._sample is None:
            if self._constant is None:  # Periodic zero forcing has no allocated field.
                return 0., None
            return float(dt*sum(weights)), self._constant

        time = start + float(C[stage])*dt
        self._history.append(self._sample(time, stage+1 < len(DHAT)))
        return dt, model.combine(*zip(weights, self._history, strict=True))


class DeviceStage(Protocol):
    """One SDIRK3-SAV trial's operations on resident fields and scalars."""
    @property
    def context(self) -> AbstractContextManager[Any]: ...

    @property
    def scalar(self) -> Any: ...

    @property
    def forcing(self) -> StageForcing: ...

    def nonlinear(self, velocity: Any) -> tuple[Any, Any]: ...
    def pack_loads(self, rhs: tuple[WeightedTerm, ...], convection: list[WeightedTerm]) -> Any: ...
    def solve_stage(self, loads: Any, *, shift: float) -> DeviceResponses: ...
    def combine_into(self, out: Any, *terms: WeightedTerm) -> None: ...
    def correct(self, predictor: Any, dt: float, d: float, rhs: Any,
                solved: DeviceResponses, lifting: Any) -> DeviceCorrection: ...
    def work(self, load: Any, velocity: Any, lifting: Any) -> Any: ...
    def check(self, velocity: Any, pressure: Any, loads: DeviceLoads,
              predictor: Any, correction: DeviceCorrection, scalar_residual: Any, *,
              shift: float, dt: float, response: Any) -> tuple[Any, Any]: ...
    def finish(self, t: float, velocity: Any, r: Any, embedded: Any,
               linear: Any, stages: list[Any]) -> Trial: ...


class DeviceModel(EvolutionModel, Protocol):
    nu: float

    def _sdirk3_mrsav_device(self, state: Any) -> DeviceStage: ...
