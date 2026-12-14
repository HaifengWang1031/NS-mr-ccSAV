"""Operations shared by the time integrators and the spatial discretisations.

EvolutionModel supplies the state, vector arithmetic and diagnostics needed by
the drivers. Model adds the spatial operators used in ordinary and SAV stages.
The Momentum adapter handles load representations and work pairings, including
FEM weak loads and QG mass weighting. Resident SDIRK3 uses a narrower device
interface to keep full fields off the host.

The name "velocity" in the common interface includes packed coupled fields.
Only the spatial model knows their layout. Examples include MAC faces, spectral
coefficients, the two MHD fields and the two QG streamfunctions. The pressure
can be empty when the model eliminates it. The force is a replaceable callable.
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

    def state(self, t: float, velocity: Any, r: float = 0.0) -> Any:
        """Build a state at time `t` from a velocity and the scalar r."""

    def combine(self, *terms: tuple[float, Any]) -> Any:
        """Sum of scalar*field pairs, accumulated in the order given.

        Works for any field the model carries (packed velocity or pressure), so a
        stage can build its right-hand side without knowing the vector type.
        """

    def inner(self, left: Any, right: Any) -> float:
        """Model energy pairing, which can differ from the load pairing."""

    def diagnostics(self, state: Any) -> dict[str, float]:
        """Finite scalar diagnostics for this model and state."""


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
        """Return convection and the known boundary contribution to SAV work.

        For a closed cavity this is the pairing with the fixed lifting.
        Open flow also subtracts the convective boundary power.
        """

    def apply_K(self, velocity: Any) -> Any:
        """Implicit spatial term, including any fixed lifting contribution."""

    def apply_G(self, pressure: Any) -> Any:
        """Discrete gradient: pressure to velocity."""

    def apply_D(self, velocity: Any) -> Any:
        """Continuity constraint, including any fixed boundary contribution.

        For velocity-pressure models, G = -D* refers to the homogeneous
        linear part of D in the model pairing.
        """

    def physical_divergence_inf(self, velocity: Any) -> float:
        """Physical divergence diagnostic, including any boundary lifting."""

    def stage_divergences(self, velocity: Any) -> tuple[float, float]:
        """Physical divergence and algebraic continuity residual for one stage."""

    def max_abs(self, field: Any) -> float:
        """Infinity norm, used by the stage residual and divergence checks."""

    def solve(self, rhs: Any, *, mass: float, viscosity: float) -> SolveResult:
        """Solve one shifted linear system with the model's boundary data.

        In coefficient-form NS this is (mass*I + viscosity*K)v + Gp = rhs
        subject to continuity. QG uses mass*M + viscosity*L without pressure.
        """

    def solve_columns(self, columns: Sequence[Any], *, mass: float, viscosity: float) -> list[SolveResult]:
        """One solve per right-hand side, in the order given.

        Only the first SAV response carries nonhomogeneous boundary data.
        The remaining columns are homogeneous corrections. Backends may solve
        all columns together. Check the backend for per-column or batch diagnostics.
        """

    def stage(
        self,
        pressure: Any,
        residual: float,
        divergence_inf: float,
        r: float = 0.0,
        candidates: Sequence[float] = (),
        root_residuals: Sequence[float] = (),
        scalar_residual: float = 0.0,
        *,
        continuity_residual: float = float("nan"),
    ) -> Any:
        """Build a stage record, taking ownership of any payload the model allocated."""


if TYPE_CHECKING:
    # Realisations are checked against the seam here rather than in a test: the type
    # checker only inspects the packages in mypy's `files`, which exclude tests/, so a
    # conformance assignment inside a test file would never be read. A missing or wrongly
    # typed member fails these assignments.
    from .mac_ns import MACNavierStokes
    from .mac_boussinesq import MACBoussinesq
    from .spectral.model import SpectralModel
    from .spectral.mhd import LegendreMHD
    from .fourier.model import FourierModel
    from .fourier.mhd import FourierMHD
    from .fourier.qg import FourierQG
    from .channel.model import ChannelModel
    from .fourier_legendre import FourierLegendreMHD
    from .fem.model import FEMModel

    _staggered_realisation: type[Model] = MACNavierStokes
    _boussinesq_realisation: type[Model] = MACBoussinesq
    _spectral_realisation: type[Model] = SpectralModel
    _legendre_mhd_realisation: type[Model] = LegendreMHD
    _fourier_realisation: type[Model] = FourierModel
    _mhd_realisation: type[Model] = FourierMHD
    _qg_realisation: type[Model] = FourierQG
    _channel_realisation: type[Model] = ChannelModel
    _fem_realisation: type[Model] = FEMModel
    _channel_spectral_mhd: type[Model] = FourierLegendreMHD
