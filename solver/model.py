"""The seam a discretisation supplies so the two schemes are written once.

`solver/schemes/` reach a model only through the members below, which is what lets
the same `SDIRK2` and `SDIRK2MRSAV` code drive the staggered MAC model
(`solver/mac_ns.py`) and the spectral model (`solver/spectral/model.py`). Confirmed
scope, migration slices and test seams: `docs/model-seam-spec.md`.

Two deliberate typing choices:

- Payloads that differ between realisations (the packed velocity, the pressure field,
  the state, the trial and the stage) are typed `Any`, because the MAC model carries
  ndarrays plus `core.State` while the spectral model carries coefficient vectors with
  its own lifting bookkeeping. The schemes treat them as opaque values passed back to
  the model, so the seam stays honest instead of pretending one type serves both.
- `force` is declared as a data member rather than a method, because the models store
  it as a callable attribute (the cavity load and the isotropic forcing both replace it
  at run time).
"""
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np


def stage_divergences(model: Any, velocity: Any) -> tuple[float, float]:
    combined = getattr(model, "stage_divergences", None)
    if combined is not None:
        return combined(velocity)
    return (
        model.physical_divergence_inf(velocity),
        model.max_abs(model.apply_D(velocity)),
    )

class SolveResult(Protocol):
    """What a shifted Stokes solve returns: a velocity, a pressure and its own checks."""
    velocity: Any
    pressure: Any
    residual: float
    divergence_inf: float

class EvolutionModel(Protocol):
    """Opaque state and field operations needed by the time drivers."""

    def vector(self, state: Any) -> Any:
        """Pack a state into the model's velocity representation."""

    def state(self, t: float, velocity: Any, r: float = 0.) -> Any:
        """Build a state at time `t` from a velocity and the scalar r."""

    def combine(self, *terms: tuple[float, Any]) -> Any:
        """Sum of scalar*field pairs, accumulated in the order given.

        Works for any field the model carries (packed velocity or pressure), so a
        stage can build its right-hand side without knowing the vector type.
        """

    def inner(self, left: Any, right: Any) -> float:
        """Velocity-space inner product, including the cell-area weight."""

    def diagnostics(self, state: Any) -> dict[str, float]:
        """Kinetic energy, modified energy, divergence, H1 seminorm and r."""


def _finite_velocity(model: EvolutionModel, velocity: Any) -> bool:
    check = getattr(model, '_finite_velocity', None)
    return bool(np.isfinite(velocity).all()) if check is None else bool(check(velocity))


class Model(EvolutionModel, Protocol):
    """The full spatial model used by the general-purpose stage operations."""

    nu: float
    force: Callable[[float], Any]

    def nonlinear(self, velocity: Any) -> Any:
        """Convective term N(v) on the model's velocity representation."""

    def nonlinear_with_lifting(self, velocity: Any) -> tuple[Any, float]:
        """Return convection and its weak pairing with the fixed boundary lifting."""

    def apply_K(self, velocity: Any) -> Any:
        """Positive linear dissipation operator; negative Laplacian in NS models."""

    def apply_G(self, pressure: Any) -> Any:
        """Discrete gradient: pressure to velocity."""

    def apply_D(self, velocity: Any) -> Any:
        """Discrete divergence: velocity to pressure. G = -D* in the model pairing."""

    def physical_divergence_inf(self, velocity: Any) -> float:
        """Physical divergence diagnostic, including any boundary lifting."""

    def stage_divergences(self, velocity: Any) -> tuple[float, float]:
        """Physical divergence and algebraic continuity residual for one stage."""

    def max_abs(self, field: Any) -> float:
        """Infinity norm, used by the stage residual and divergence checks."""

    def solve(self, rhs: Any, *, mass: float, viscosity: float) -> SolveResult:
        """Shifted Stokes solve: (mass*I + viscosity*K) v + G p = rhs, D v = 0."""

    def solve_columns(self, columns: Sequence[Any], *, mass: float, viscosity: float) -> list[SolveResult]:
        """One solve per right-hand side, in the order given.

        The SAV stage needs two right-hand sides sharing a matrix. A backend that can
        batch them may do so internally and split the columns, which is bit-exact;
        one that cannot may loop.
        """

    def stage(self, pressure: Any, residual: float, divergence_inf: float, r: float = 0.,
              candidates: Sequence[float] = (), root_residuals: Sequence[float] = (),
              scalar_residual: float = 0., *, continuity_residual: float = float("nan")) -> Any:
        """Build a stage record, taking ownership of any payload the model allocated."""


if TYPE_CHECKING:
    # Realisations are checked against the seam here rather than in a test: the type
    # checker only inspects the packages in mypy's `files`, which exclude tests/, so a
    # conformance assignment inside a test file would never be read. A missing or wrongly
    # typed member fails these assignments.
    from .mac_ns import MACNavierStokes
    from .mac_boussinesq import MACBoussinesq
    from .spectral.model import SpectralModel
    from .fourier.model import FourierModel
    from .fourier.mhd import FourierMHD
    from .fourier.qg import FourierQG
    from .channel.model import ChannelModel
    from .fem.model import FEMModel
    _staggered_realisation: type[Model] = MACNavierStokes
    _boussinesq_realisation: type[Model] = MACBoussinesq
    _spectral_realisation: type[Model] = SpectralModel
    _fourier_realisation: type[Model] = FourierModel
    _mhd_realisation: type[Model] = FourierMHD
    _qg_realisation: type[Model] = FourierQG
    _channel_realisation: type[Model] = ChannelModel
    _fem_realisation: type[Model] = FEMModel
