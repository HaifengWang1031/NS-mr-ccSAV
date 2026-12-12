"""Accepted state and stage diagnostics; schemes do not mutate their input."""

from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar
from .mac.grid import Array
from .model import EvolutionModel, Model


@dataclass(frozen=True)
class State:
    t: float
    u: Array
    v: Array
    r: float = 0.0


@dataclass
class Stage:
    pressure: Any
    residual: float
    divergence_inf: float
    r: float = 0.0
    candidates: list[float] = field(default_factory=list)
    root_residuals: list[float] = field(default_factory=list)
    scalar_residual: float = 0.0
    continuity_residual: float = float("nan")
    correction_predictor: float = float('nan')
    corrections: list[float] = field(default_factory=list)
    frozen_factor: float = float('nan')


def stage_diagnostics(stage: Stage) -> dict[str, Any]:
    """Accepted-stage record; legacy root fields and fixed corrections have distinct meanings."""
    return {
        'r': stage.r,
        'candidates': stage.candidates,
        'root_residuals': stage.root_residuals,
        'root_count': len(stage.candidates),
        'residual': stage.residual,
        'scalar_residual': stage.scalar_residual,
        'divergence_inf': stage.divergence_inf,
        'continuity_residual': stage.continuity_residual,
        'correction_predictor': stage.correction_predictor,
        'corrections': stage.corrections,
        'correction_count': len(stage.corrections),
        'frozen_factor': stage.frozen_factor,
    }


@dataclass
class Trial:
    state: Any
    stages: list[Stage]
    embedded_velocity: Any | None = None


@dataclass
class History:
    """Legacy import for callers storing a state and count. The drivers use Result.final."""

    state: Any
    accepted_steps: int = 0


_ModelT = TypeVar('_ModelT', bound=EvolutionModel, contravariant=True, default=Model)


class Scheme(Protocol[_ModelT]):
    name: str

    def step(self, model: _ModelT, state: Any, dt: float) -> Trial: ...
