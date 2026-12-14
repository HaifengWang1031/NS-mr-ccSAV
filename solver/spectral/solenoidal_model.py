"""No-slip Legendre velocity in the pointwise kernel of divergence.

State and forcing keep the two full Dirichlet coefficient arrays. Only the
implicit solve reduces to curl coordinates. The stage equations are unchanged.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core import State
from ..model import SolveResult
from ..momentum import Momentum
from .assembly import Array, Space
from .model import SpectralSolution, _LegendreFields
from .quadrature import QuadratureCache, QuadraturePlan
from .solenoidal import SolenoidalStokes
from .solenoidal_lifting import SolenoidalLid
from .solenoidal_pressure import PressureRecovery

Field = Callable[[Array, Array], Array]


@dataclass(frozen=True)
class _LidFlux:
    """Fixed self-advection and weighted derivatives for the lifting work."""

    plan: QuadraturePlan
    u: Array
    v: Array
    xx: Array
    xy: Array
    yy: Array
    self_advection: Array

    @classmethod
    def build(cls, plan: QuadraturePlan, lid: SolenoidalLid) -> _LidFlux:
        u, v = lid.velocity(plan.x, plan.y)
        ux, uy, vx, vy = lid.derivatives(plan.x, plan.y)
        # Only the stationary stress has a nonzero tangential trace. Keep the
        # original skew projection for it to limit high-mode cancellation.
        uv = u*v
        nx = plan._riesz_skew(u*ux+v*uy, u*u, uv)
        ny = plan._riesz_skew(u*vx+v*vy, uv, v*v)
        return cls(plan, u, v, plan.weight*ux, plan.weight*(uy+vx), plan.weight*vy,
                   np.concatenate((nx.ravel(), ny.ravel())))


class _ProjectedMomentum(Momentum):
    """Test the combined stage against all curl basis functions when pressure is eliminated."""

    model: 'SolenoidalModel'

    def residual(self, defect: Array, rhs: Array, convection: Array | None = None,
                 factor: float = 0.) -> float:
        def norm(field: Array) -> float:
            return self.model.max_abs(self.model.stokes.Z.T @ self.model._load(field))

        scale = 1 + norm(rhs)
        if convection is not None:
            scale += factor*norm(convection)
        return norm(defect)/scale


class SolenoidalModel(_LegendreFields):
    """Exactly divergence-free velocity. Store the homogeneous part of the total flow."""

    def __init__(self, space: Space, nu: float, *, force: Callable[[float], Array] | None = None,
                 tolerance: float = 1e-10, cache_size: int = 4, dealias: int = 8,
                 lifting: SolenoidalLid | None = None, recover_pressure: bool = True,
                 linear_solver: str = 'direct') -> None:
        if lifting is not None and (not isinstance(lifting, SolenoidalLid) or lifting.space != space):
            raise ValueError('Expected a SolenoidalLid on the same space')
        super().__init__(space, nu, force=force, dealias=dealias, lifting=lifting)
        self.stokes = SolenoidalStokes(space, tolerance=tolerance, cache_size=cache_size,
                                      linear_solver=linear_solver)
        self.linear_solver = linear_solver
        self.mass, self.stiffness = self.stokes.mass, self.stokes.stiffness
        self._quadrature = QuadratureCache(space)
        self._flux_lid: _LidFlux | None = None
        self._pressure = PressureRecovery(space) if recover_pressure else None
        self.pressure_space = Space(space.size+2, space.lx, space.ly)

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        """Conservative form on the curl space, retaining both momentum loads.

        The total velocity is solenoidal and tangent to the walls. Integration
        by parts therefore also holds for the nonzero trace of the lid test.
        """
        if type(self.space) is not Space or (self.lifting is not None and type(self.lifting) is not SolenoidalLid):
            return super().nonlinear_with_lifting(velocity)
        plan = self._quadrature.get(self.quadrature_extra)
        cu, cv = np.asarray(velocity).reshape(2, self.space.size, self.space.size)
        u, v = plan.convection_values(cu), plan.convection_values(cv)
        if self.lifting is None:
            lid = None
            uu, uv, vv = u*u, u*v, v*v
            work = 0.
        else:
            if self._flux_lid is None or self._flux_lid.plan is not plan:
                self._flux_lid = _LidFlux.build(plan, self.lifting)
            lid = self._flux_lid
            # T(U) - T(g) without subtracting nearly equal products. The
            # stationary self-advection has zero work against g by skewness.
            uu, vv = u*(u+2*lid.u), v*(v+2*lid.v)
            uv = u*(v+lid.v) + v*lid.u
            work = -float(np.sum(uu*lid.xx + uv*lid.xy + vv*lid.yy))
        nx = plan.flux_divergence(uu, uv)
        ny = plan.flux_divergence(uv, vv)
        result = np.concatenate((nx.ravel(), ny.ravel()))
        if lid is not None:
            result += lid.self_advection
        return result, work

    def project_velocity(self, u: Field, v: Field, extra: int = 8) -> Array:
        """Project a total velocity after subtracting the lid. Force components use project."""
        plan = self._quadrature.get(extra)
        x, y = np.meshgrid(plan.x, plan.y)
        fields = np.stack([np.broadcast_to(f(x, y), x.shape) for f in (u, v)])
        if self.lifting is not None:
            fields = fields - np.stack(self.lifting.velocity(plan.x, plan.y))
        loads = np.stack([plan.project(component) for component in fields])
        return self.stokes.solve_loads(loads.reshape(-1, 1), mass=1., viscosity=0.)[:, 0]

    def _checked_velocity(self, velocity: Array) -> Array:
        field = np.asarray(velocity)
        if (field.shape != (2*self.modes,) or field.dtype.kind not in 'iuf'
                or not np.isfinite(field).all()):
            raise ValueError('Expected a finite, real, packed Legendre velocity')
        field = field.astype(float, copy=False)
        norm = self.max_abs(self.apply_D(field))
        if not np.isfinite(norm) or norm > self.stokes.tolerance*(1+self.max_abs(field)):
            raise ValueError('Velocity is not divergence-free. Use project_velocity for initial data.')
        return field

    def vector(self, state: State) -> Array:
        """Raw or mutated State objects must satisfy the same constraint as new states."""
        shape = (self.space.size, self.space.size)
        if np.shape(state.u) != shape or np.shape(state.v) != shape:
            raise ValueError('Expected two Legendre coefficient arrays for this space')
        return self._checked_velocity(super().vector(state))

    def state(self, t: float, velocity: Array, r: float = 0.) -> State:
        return super().state(t, self._checked_velocity(velocity), r)

    def _load(self, vector: Array) -> Array:
        return (self.mass @ vector.reshape(2, -1).T).T.ravel()

    def stage_momentum(self) -> Momentum:
        return _ProjectedMomentum(self) if self._pressure is None else Momentum(self)

    def zero_pressure(self) -> Array:
        return np.empty(0) if self._pressure is None else np.zeros(self.pressure_space.size**2)

    def max_abs(self, field: Array) -> float:
        return float(np.max(np.abs(field), initial=0.))

    def apply_G(self, pressure: Array) -> Array:
        if self._pressure is None:
            if pressure.size:
                raise ValueError('Pressure is eliminated from the curl equations')
            return self.zero_velocity()
        if pressure.shape != self._pressure.weights.shape:
            raise ValueError('Expected full Legendre pressure coefficients')
        gradient = -self.stokes.D.T @ (self._pressure.weights * pressure)
        return np.concatenate([self._mass_solve(load) for load in np.split(gradient, 2)])

    def apply_D(self, velocity: Array) -> Array:
        """Every divergence coefficient, including modes above the weak pressure cutoff."""
        return self.stokes.D @ velocity

    def solve(self, rhs: Array, *, mass: float, viscosity: float,
              with_boundary_data: bool = True) -> SolveResult:
        return self._solve_columns([rhs], mass, viscosity, with_boundary_data)[0]

    def solve_columns(self, columns: Sequence[Array], *, mass: float,
                      viscosity: float) -> list[SolveResult]:
        return self._solve_columns(columns, mass, viscosity, True)

    def _solve_columns(self, columns: Sequence[Array], mass: float, viscosity: float,
                       with_boundary_data: bool) -> list[SolveResult]:
        if not columns:
            return []
        fields = np.stack(columns)
        if fields.shape != (len(columns), 2*self.modes) or fields.dtype.kind not in 'iuf':
            raise ValueError('Expected real packed Legendre columns')
        loads = (self.mass @ fields.reshape(-1, self.modes).T).T.reshape(fields.shape).T
        if with_boundary_data and self._lifting is not None:
            loads[:, 0] -= viscosity*np.stack(self._lifting[:2]).ravel()
        velocity, defect, residual = self.stokes.solve_checked(loads, mass=mass, viscosity=viscosity)
        if self._pressure is not None:
            pressure = self._pressure.recover(defect.T)
            # Check all momentum rows, including those not used for reconstruction.
            remainder = defect - self.stokes.D.T @ (pressure*self._pressure.weights).T
            full = np.max(np.abs(remainder), axis=0)/(1 + np.max(np.abs(loads), axis=0))
            if not np.isfinite(pressure).all() or not np.isfinite(full).all() or np.any(full > self.stokes.tolerance):
                raise RuntimeError(f'Pressure recovery failed full momentum check: {full}')
            residual = np.maximum(residual, full)
        else:
            pressure = np.empty((len(columns), 0))
        results: list[SolveResult] = []
        for index, field in enumerate(velocity.T):
            u, v = field.reshape(2, self.space.size, self.space.size)
            physical = self._divergence_inf(u, v, with_lifting=with_boundary_data and index == 0)
            if not np.isfinite(physical):
                raise RuntimeError('Nonfinite physical divergence')
            results.append(SpectralSolution(field, pressure[index], float(residual[index]), physical))
        return results

    def performance_metrics(self) -> dict[str, int]:
        """Count prepared shifts and RHS batches, including refinement solves."""
        return dict(stokes_factorizations=self.stokes.factorizations, stokes_solves=self.stokes.solves)

    def close(self) -> None:
        self.stokes.close()
        self._flux_lid = None
        super().close()


if TYPE_CHECKING:
    from ..model import Model
    _solenoidal_realisation: type[Model] = SolenoidalModel
