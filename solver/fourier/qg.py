"""Pressure-free two-layer beta-plane QG in a strictly dealiased Fourier space."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..core import Stage
from ..model import SolveResult
from ..momentum import Momentum
from .space import ComplexArray, FourierSpace, RealArray


@dataclass(frozen=True, eq=False)
class QGState:
    """A gauged spectral state with read-only real samples on demand."""

    t: float
    r: float
    _model: FourierQG = field(repr=False)
    _spectral: ComplexArray = field(repr=False)

    @cached_property
    def _fields(self) -> RealArray:
        z = self._spectral
        fields = self._model.space.to_physical(np.stack((z, -self._model._mass(z))))
        fields.flags.writeable = False
        return fields

    @property
    def psi1(self) -> RealArray:
        return self._fields[0, 0]

    @property
    def psi2(self) -> RealArray:
        return self._fields[0, 1]

    @property
    def q1(self) -> RealArray:
        return self._fields[1, 0]

    @property
    def q2(self) -> RealArray:
        return self._fields[1, 1]


@dataclass
class _QGResponse:
    velocity: ComplexArray  # Two streamfunctions, the shared scheme's packed field.
    pressure: ComplexArray
    residual: float
    divergence_inf: float


class FourierQG:
    """Equal-depth two-layer QG with optional continuous high-mode PV damping.

    Layer 1 is upper. Perturbation PV is q = -M psi and does not include beta*y.
    The stage linear operator owns all physical coefficients; `nu` is the unit
    multiplier used by the shared IMEX formulas, not a physical viscosity.
    The damping rate is filter_strength * max(|k| - filter_cutoff, 0)**4
    in physical wave numbers. Zero strength disables it.
    """

    nu = 1.

    def __init__(self, space: FourierSpace, *, deformation_radius: float = 1.,
                 beta: float = 0., r_t: float = 0., r_m: float = 0.,
                 tau_eq: RealArray | None = None, filter_cutoff: float | None = None,
                 filter_strength: float = 0.) -> None:
        if (not np.isfinite([deformation_radius, beta, r_t, r_m]).all()
                or deformation_radius <= 0. or min(r_t, r_m) < 0.):
            raise ValueError('QG requires a finite positive deformation radius, finite beta and nonnegative rates')
        inverse_radius = 1./deformation_radius
        self._f = inverse_radius*inverse_radius
        if not np.isfinite(self._f) or self._f <= 0.:
            raise ValueError('QG coupling must be finite and positive')
        self.space = space
        self._r_t = r_t
        self._linear_diagonal: ComplexArray = np.multiply(space.kx, -1j*beta, dtype=np.complex128)
        self._linear_coupling: float | RealArray = r_t*self._f
        self._filter_rate: RealArray | None = None
        if (not np.isfinite(filter_strength) or filter_strength < 0.
                or (filter_cutoff is not None and (not np.isfinite(filter_cutoff) or filter_cutoff <= 0.))
                or (filter_strength > 0. and filter_cutoff is None)):
            raise ValueError('QG filter requires a finite nonnegative strength and an explicit positive cutoff when enabled')
        if filter_strength > 0. and filter_cutoff is not None:
            # Store the PV rate and fold its mass-weighted terms into the linear load.
            with np.errstate(over='ignore', invalid='ignore'):
                rate = np.maximum(np.sqrt(space.k2)-filter_cutoff, 0.)
                np.square(rate, out=rate)
                np.square(rate, out=rate)
                rate *= filter_strength
                self._linear_diagonal.real[:] = rate*space.k2
                self._linear_coupling = r_t*self._f+rate*self._f
            if not (np.isfinite(self._linear_diagonal).all() and np.isfinite(self._linear_coupling).all()):
                raise ValueError('QG filter produces nonfinite linear coefficients')
            self._filter_rate = rate
        self._drag = r_m*space.k2
        self._zero = np.zeros((2, *space.spectral_shape), dtype=complex)
        self._zero.flags.writeable = False
        self._pressure = np.empty(0, dtype=complex)
        self._force = self._zero
        if tau_eq is not None:
            profile = np.asarray(tau_eq)
            if profile.shape != (space.ny,):
                raise ValueError('QG thermal equilibrium must have one sample per y node')
            thermal = (r_t*self._f)*space.to_spectral(np.broadcast_to(profile[:, None], space.shape))
            self._force = np.stack((thermal, -thermal))
            self._force.flags.writeable = False
        self.force: Callable[[float], ComplexArray] = self._evaluate_force
        self._shift_key: tuple[float, float] | None = None
        self._inverse: tuple[ComplexArray, ComplexArray, ComplexArray] | None = None

    def initial(self, psi1: RealArray, psi2: RealArray, *, t: float = 0., r: float = 0.) -> QGState:
        """Project two real (ny, nx) streamfunctions onto the retained band."""
        samples = np.stack((psi1, psi2))
        if samples.shape != (2, *self.space.shape):
            raise ValueError('QG streamfunctions must have shape (ny, nx)')
        return self.state(t, self.space.to_spectral(samples), r)

    def vector(self, state: QGState) -> ComplexArray:
        if state._model is not self:
            raise ValueError('QG state belongs to a different model')
        return state._spectral

    def state(self, t: float, velocity: ComplexArray, r: float = 0.) -> QGState:
        if not np.isfinite([t, r]).all():
            raise ValueError('QG state requires finite time and auxiliary scalar')
        z = self.space.check_velocity(velocity).copy()
        # The barotropic constant is a gauge; the baroclinic constant is dynamic.
        mean = .5*(z[0, 0, 0].real-z[1, 0, 0].real)
        z[:, 0, 0] = (mean, -mean)
        z.flags.writeable = False
        return QGState(t, r, self, z)

    def stage_momentum(self) -> Momentum:
        return _QGMomentum(self)

    def _mass(self, z: ComplexArray) -> ComplexArray:
        stretch = self._f*(z[0]-z[1])
        result = self.space.k2*z
        result[0] += stretch
        result[1] -= stretch
        return result

    def inner(self, left: ComplexArray, right: ComplexArray) -> float:
        """The energy inner product, distinct from the weak-load pairing."""
        return self.space.inner(left, self._mass(right))

    def combine(self, *terms: tuple[float, ComplexArray]) -> ComplexArray:
        coefficient, first = terms[0]
        result = coefficient*first
        for coefficient, value in terms[1:]:
            result += coefficient*value
        return result

    def apply_K(self, velocity: ComplexArray) -> ComplexArray:
        coupling = self._linear_coupling*(velocity[0]-velocity[1])
        result = self._linear_diagonal*velocity
        result[0] += coupling
        result[1] += self._drag*velocity[1]-coupling
        return result

    def apply_G(self, pressure: ComplexArray) -> ComplexArray:
        return self._zero

    def apply_D(self, velocity: ComplexArray) -> ComplexArray:
        dx, dy = 1j*self.space.kx, 1j*self.space.ky
        u, v = -dy*velocity, dx*velocity
        return dx*u+dy*v

    def _divergence_maxima(self, divergence: ComplexArray) -> RealArray:
        physical = self.space.to_physical(divergence)
        np.abs(physical, out=physical)
        return np.max(physical, axis=(-2, -1))

    def physical_divergence_inf(self, velocity: ComplexArray) -> float:
        return self.stage_divergences(velocity)[0]

    def stage_divergences(self, velocity: ComplexArray) -> tuple[float, float]:
        divergence = self.apply_D(velocity)
        physical = float(np.max(self._divergence_maxima(divergence)))
        if not np.isfinite(physical) or physical > 1e-8*(1.+self.max_abs(velocity)):
            raise RuntimeError(f'Fourier QG full-grid divergence check failed: {physical}')
        return physical, self.max_abs(divergence)

    def max_abs(self, field: ComplexArray) -> float:
        return float(np.max(np.abs(field), initial=0.))

    def _evaluate_force(self, t: float) -> ComplexArray:
        return self._force

    def nonlinear(self, velocity: ComplexArray) -> ComplexArray:
        """Return the weak load -J(psi,q) for each layer, not M^{-1} times it."""
        s = self.space
        z = s.check_velocity(velocity)
        q = -self._mass(z)
        dx, dy = 1j*s.kx, 1j*s.ky
        px, py, qx, qy = s.to_physical(np.stack((dx*z, dy*z, dx*q, dy*q)))
        load = s.to_spectral(py*qx-px*qy)
        load[:, 0, 0] = 0.  # Each period-integrated Jacobian is zero.
        return load

    def nonlinear_with_lifting(self, velocity: ComplexArray) -> tuple[ComplexArray, float]:
        return self.nonlinear(velocity), 0.

    def _shift_inverse(self, mass: float, shift: float) -> tuple[ComplexArray, ComplexArray, ComplexArray]:
        key = mass, shift
        if self._shift_key == key and self._inverse is not None:
            return self._inverse
        # In barotropic/baroclinic coordinates the drag adds g[[1,-1],[-1,1]].
        b = shift*self._linear_diagonal
        b += mass*self.space.k2
        c = b+2.*self._f*(mass+shift*self._r_t)
        if self._filter_rate is not None:
            c += (2.*self._f*shift)*self._filter_rate
        g = (.5*shift)*self._drag
        det = b*c+(b+c)*g
        det[0, 0] = 1.  # Solve only the baroclinic equation at k=0.
        inverse_det: ComplexArray = np.reciprocal(det, out=det)
        bb, bc, cc = inverse_det*(c+g), inverse_det*g, inverse_det*(b+g)
        bb[0, 0], cc[0, 0] = 0., 1./c[0, 0]
        inverse = bb, bc, cc
        self._inverse = inverse
        self._shift_key = key
        return inverse

    def solve(self, rhs: ComplexArray, *, mass: float, viscosity: float) -> SolveResult:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def solve_columns(self, columns: Sequence[ComplexArray], *, mass: float,
                      viscosity: float) -> list[SolveResult]:
        """Solve each RHS with the common block matrix mass*M + viscosity*L."""
        if not np.isfinite([mass, viscosity]).all() or mass <= 0. or viscosity < 0.:
            raise ValueError('QG stage requires positive mass and a nonnegative linear shift')
        if not len(columns):
            return []
        bb, bc, cc = self._shift_inverse(mass, viscosity)
        responses: list[SolveResult] = []
        for column in columns:
            rhs = self.space.check_velocity(column)
            scale = 1.+self.max_abs(rhs)
            rhs_b, rhs_c = .5*(rhs[0]+rhs[1]), .5*(rhs[0]-rhs[1])
            if abs(rhs_b[0, 0]) > 1e-12*scale:
                raise ValueError('QG load has an incompatible barotropic mean')
            b, c = bb*rhs_b+bc*rhs_c, bc*rhs_b+cc*rhs_c
            z = np.stack((b+c, b-c))
            defect = mass*self._mass(z)+viscosity*self.apply_K(z)-rhs
            residual = self.max_abs(defect)/scale
            if not np.isfinite(residual) or residual > 1e-8:
                raise RuntimeError(f'Fourier QG full stage response residual: {residual}')
            divergence = self.physical_divergence_inf(z)
            responses.append(_QGResponse(z, self._pressure, residual, divergence))
        return responses

    def stage(self, pressure: ComplexArray, residual: float, divergence_inf: float,
              r: float = 0., candidates: Sequence[float] = (), root_residuals: Sequence[float] = (),
              scalar_residual: float = 0., *, continuity_residual: float = float('nan')) -> Stage:
        return Stage(self._pressure.real, residual, divergence_inf, r, list(candidates),
                     list(root_residuals), scalar_residual, continuity_residual)

    def diagnostics(self, state: QGState) -> dict[str, float]:
        z = self.vector(state)
        s = self.space
        tau = z[0]-z[1]
        area = s.area
        kinetic_1 = .5*s.inner(z[0], s.k2*z[0])/area
        kinetic_2 = .5*s.inner(z[1], s.k2*z[1])/area
        potential = .5*self._f*s.inner(tau, tau)/area
        total = kinetic_1+kinetic_2+potential
        div1, div2 = self._divergence_maxima(self.apply_D(z))
        result = {'kinetic_1': kinetic_1, 'kinetic_2': kinetic_2, 'potential': potential,
                  'total_energy': total, 'modified_energy': total+.5*(state.r-1.)**2/area,
                  'thermal_input': s.inner(tau, self._force[0])/area,
                  'thermal_dissipation': 2.*self._r_t*potential,
                  'bottom_drag_dissipation': s.inner(z[1], self._drag*z[1])/area,
                  'divergence_inf': float(max(div1, div2)),
                  'divergence_1_inf': float(div1), 'divergence_2_inf': float(div2), 'r': state.r}
        if self._filter_rate is not None:
            mass = self._mass(z)
            filtered_load = self._filter_rate*mass
            result['filter_energy_dissipation'] = s.inner(z, filtered_load)/area
            result['filter_enstrophy_dissipation'] = s.inner(mass, filtered_load)/area
        return result


class _QGMomentum(Momentum):
    def __init__(self, model: FourierQG) -> None:
        super().__init__(model)
        self.qg = model

    def mass(self, velocity: ComplexArray) -> ComplexArray:
        return self.qg._mass(velocity)

    def pair(self, load: ComplexArray, velocity: ComplexArray) -> float:
        return self.qg.space.inner(load, velocity)

    def cauchy_scale(self, load: ComplexArray, velocity: ComplexArray) -> float:
        inner = self.qg.space.inner
        return float(np.sqrt(inner(load, load)*inner(velocity, velocity)))
