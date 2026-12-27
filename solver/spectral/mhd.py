"""Incompressible resistive MHD on a nonperiodic rectangle in Alfvén units.

Use clamped curls for no-slip velocity and Dirichlet curls for magnetic flux.
The packed unknown is [u, v, a] with B=(a_y,-a_x) plus an optional uniform
background field. The conducting condition B.n=0 holds for the perturbation
(the total normal flux is unchanged by a uniform field); j=0 is natural in the
magnetic curl-curl form.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..core import Stage
from ..model import SolveResult
from ..momentum import Momentum
from ._mhd_fields import Axis, magnetic_divergence, project_fluxes, reconstruct, weak_load, weighted_fluxes
from .assembly import Array, Space
from .magnetic import MagneticSolver
from .model import SpectralSolution
from .solenoidal import SolenoidalStokes, _finite
from .solenoidal_pressure import PressureRecovery


@dataclass(frozen=True)
class LegendreMHDState:
    """Three real Dirichlet coefficient tables in [x mode, y mode] order."""
    t: float
    u: Array
    v: Array
    a: Array
    r: float = 0.


class _WeakLoads(Momentum):
    """Pair Galerkin loads directly with coefficients. No second mass factor."""
    model: LegendreMHD

    def mass(self, velocity: Array) -> Array:
        return self.model.mass(velocity)

    def force(self, t: float) -> Array:
        return self.model._packed(self.model.force(t))

    def pair(self, load: Array, velocity: Array) -> float:
        return float(load @ velocity)

    def cauchy_scale(self, load: Array, velocity: Array) -> float:
        return float(np.linalg.norm(load)*np.linalg.norm(velocity))


class LegendreMHD:
    """Double solenoidal Legendre model. Force callbacks return packed weak loads."""

    def __init__(self, space: Space, nu: float, eta: float, *,
                 force: Callable[[float], Array] | None = None,
                 linear_solver: str = 'direct', tolerance: float = 1e-10,
                 background_bx: float = 0., background_by: float = 0.) -> None:
        if not all(_finite(v) and v > 0. for v in (nu, eta)):
            raise ValueError('Expected finite positive viscosity and magnetic diffusivity')
        if not all(_finite(v) for v in (background_bx, background_by)):
            raise ValueError('Expected finite uniform background magnetic field')
        self.space, self.nu, self.eta = space, float(nu), float(eta)
        self.background_bx, self.background_by = float(background_bx), float(background_by)
        self.stokes = SolenoidalStokes(space, linear_solver=linear_solver, tolerance=tolerance)
        self.pressure = PressureRecovery(space)
        self.n = n = space.size
        self.modes = space.velocity_dofs
        self.linear_solver, self.tolerance = linear_solver, tolerance
        self.magnetic = MagneticSolver(n, space.lx, space.ly, tolerance=tolerance)
        # Gauss exactness 2q-1 >= 3(n+1) covers all tested quadratic products.
        self.q = max(24, (3*(n+1)+2)//2)
        x, wx, y, wy = space.nodes(extra=self.q-n)
        self.x, self.y = np.meshgrid(x, y, indexing='ij')
        self.weight = np.outer(wx, wy)
        self.X, self.Y = Axis.build(n, space.lx, x), Axis.build(n, space.ly, y)
        self.force: Callable[[float], Array] = force if force is not None else lambda t: np.zeros(3*n*n)

    def stage_momentum(self) -> Momentum:
        return _WeakLoads(self)

    def _packed(self, z: Array) -> Array:
        field = np.asarray(z)
        if (field.shape != (3*self.modes,) or field.dtype.kind not in 'iuf'
                or not np.isfinite(field).all()):
            raise ValueError('Expected three packed finite real Legendre fields')
        return field.astype(float, copy=False)

    def _checked(self, t: float, z: Array, r: float) -> Array:
        if not _finite(t) or not _finite(r):
            raise ValueError('Expected finite time and auxiliary scalar')
        field = self._packed(z)
        if self.max_abs(self.apply_D(field)) > self.tolerance*(1+self.max_abs(field)):
            raise ValueError('Non-solenoidal MHD state. Use project for physical initial data.')
        return field

    def state(self, t: float, velocity: Array, r: float = 0.) -> LegendreMHDState:
        u, v, a = self._checked(t, velocity, r).reshape(3, self.n, self.n)
        return LegendreMHDState(t, u, v, a, r)

    def vector(self, state: LegendreMHDState) -> Array:
        fields = state.u, state.v, state.a
        if any(np.shape(f) != (self.n, self.n) for f in fields):
            raise ValueError('Expected three coefficient tables on this space')
        return self._checked(state.t, np.stack(fields).ravel(), state.r)

    def combine(self, *terms: tuple[float, Array]) -> Array:
        scale, first = terms[0]
        value = scale*first
        for scale, term in terms[1:]:
            value += scale*term
        return value

    def mass(self, z: Array) -> Array:
        u, v, a = np.split(z, 3)
        m = self.stokes.mass
        return np.concatenate((m @ u, m @ v, self.magnetic.apply_mass(a)))

    def apply_K(self, velocity: Array) -> Array:
        # The integrator multiplies the entire operator by nu.
        u, v, a = np.split(velocity, 3)
        k = self.stokes.stiffness
        return np.concatenate((k @ u, k @ v, (self.eta/self.nu)*self.magnetic.apply_stiffness(a)))

    def apply_G(self, pressure: Array) -> Array:
        if pressure.shape != self.pressure.weights.shape:
            raise ValueError('Expected full Legendre pressure coefficients')
        grad = -self.stokes.D.T @ (self.pressure.weights*pressure)
        return np.concatenate((grad, np.zeros(self.modes)))

    def inner(self, left: Array, right: Array) -> float:
        return float(left @ self.mass(right))

    def sample(self, z: Array) -> tuple[Array, ...]:
        """Return u, v, Bx, By, vorticity and current at model.x, model.y."""
        u, v, bx, by, omega, j = reconstruct(z, self.X, self.Y)
        return (u, v, bx+self.background_bx, by+self.background_by, omega, j)

    def evaluate(self, state: LegendreMHDState, x: Array, y: Array) -> tuple[Array, ...]:
        """Like sample on arbitrary 1-D physical axes, output indexed [x, y]."""
        u, v, bx, by, omega, j = reconstruct(
            self.vector(state), Axis.build(self.n, self.space.lx, x),
            Axis.build(self.n, self.space.ly, y))
        return (u, v, bx+self.background_bx, by+self.background_by, omega, j)

    def load(self, fx: Array | float, fy: Array | float, gx: Array | float, gy: Array | float) -> Array:
        """Test body forces on the model grid with velocity and magnetic test functions."""
        fields = [np.asarray(f) for f in (fx, fy, gx, gy)]
        if any(f.dtype.kind not in 'iuf' or not np.isfinite(f).all() for f in fields):
            raise ValueError('Expected finite real physical fields')
        return weak_load(self.X, self.Y, self.weight, *(np.broadcast_to(f, self.x.shape) for f in fields))

    def project(self, ux: Array | float, uy: Array | float, bx: Array | float, by: Array | float) -> Array:
        """L2 projection of physical total fields onto both divergence kernels.

        The uniform background is removed before projecting the magnetic
        perturbation; a constant field is orthogonal to the zero-boundary
        magnetic curl test space, but subtracting it keeps the operation explicit.
        """
        bx_perturbation = np.asarray(bx) - self.background_bx
        by_perturbation = np.asarray(by) - self.background_by
        return self.solve(self.load(ux, uy, bx_perturbation, by_perturbation), mass=1., viscosity=0.).velocity

    def nonlinear(self, velocity: Array) -> Array:
        return self.nonlinear_with_lifting(velocity)[0]

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        fluxes = weighted_fluxes(velocity, self.X, self.Y, self.weight,
                                 background=self.background_by,
                                 background_x=self.background_bx)
        return project_fluxes(self.X, self.Y, *fluxes), 0.

    @staticmethod
    def max_abs(field: Array) -> float:
        return float(np.max(np.abs(field), initial=0.))

    def apply_D(self, velocity: Array) -> Array:
        div_u = (self.stokes.D @ velocity[:2*self.modes]).reshape(self.n+2, self.n+2)
        a = velocity[2*self.modes:].reshape(self.n, self.n)
        return np.stack((div_u, magnetic_divergence(a, self.X, self.Y)))

    def physical_divergence_inf(self, velocity: Array) -> float:
        return self.max_abs(self.X.polys @ self.apply_D(velocity) @ self.Y.polys.T)

    def stage_divergences(self, velocity: Array) -> tuple[float, float]:
        d = self.apply_D(velocity)
        modal = self.max_abs(d)
        physical = self.max_abs(self.X.polys @ d @ self.Y.polys.T)
        if (not np.isfinite([modal, physical]).all()
                or max(modal, physical) > self.tolerance*(1+self.max_abs(velocity))):
            raise RuntimeError(f'MHD divergence check failed: physical={physical}, modal={modal}')
        return physical, modal

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> SolveResult:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def solve_columns(self, columns: Sequence[Array], *, mass: float, viscosity: float) -> list[SolveResult]:
        if not columns:
            return []
        rhs = np.stack([self._packed(column) for column in columns]).T
        cut = 2*self.modes
        uv, defect, projected = self.stokes.solve_checked(rhs[:cut], mass=mass, viscosity=viscosity)
        p, full = self.pressure.recover_checked(defect.T, rhs[:cut].T, self.stokes.D)
        a, magnetic = self.magnetic.solve_checked(rhs[cut:], mass, viscosity*self.eta/self.nu)
        errors = np.maximum(np.maximum(projected, full), magnetic)
        if not np.isfinite(errors).all() or np.any(errors > self.tolerance):
            raise RuntimeError(f'MHD full equation residuals: {errors}')
        result: list[SolveResult] = []
        for i, z in enumerate(np.vstack((uv, a)).T):
            result.append(SpectralSolution(z, p[i], float(errors[i]), self.stage_divergences(z)[0]))
        return result

    def stage(self, pressure: Array, residual: float, divergence_inf: float, r: float = 0.,
              candidates: Sequence[float] = (), root_residuals: Sequence[float] = (),
              scalar_residual: float = 0., *, continuity_residual: float = float('nan')) -> Stage:
        return Stage(pressure, residual, divergence_inf, r, list(candidates), list(root_residuals),
                     scalar_residual, continuity_residual)

    def diagnostics(self, state: LegendreMHDState) -> dict[str, float]:
        z = self.vector(state)
        u, v, bx, by, omega, j = self.sample(z)
        div = self.X.polys @ self.apply_D(z) @ self.Y.polys.T
        kinetic = .5*float(np.sum(self.weight*(u*u+v*v)))
        magnetic = .5*float(np.sum(self.weight*(bx*bx+by*by)))
        return dict(total_energy=kinetic+magnetic, kinetic_energy=kinetic, magnetic_energy=magnetic,
                    dissipation=float(np.sum(self.weight*(self.nu*omega**2+self.eta*j**2))),
                    divergence_inf=self.max_abs(div[0]), magnetic_divergence_inf=self.max_abs(div[1]),
                    r=state.r)

    def close(self) -> None:
        self.stokes.close()
        self.magnetic.clear()
