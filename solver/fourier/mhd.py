"""Pressure-free, doubly periodic incompressible MHD in the Fourier model seam."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from os import getenv
from typing import Any

import numpy as np
import pyfftw
from numba import config, get_num_threads, njit

from ..core import Stage, State
from ..model import SolveResult
from ..momentum import Momentum
from ._mhd_kernels import (divergence, linear_combination, linear_combination_parallel,
                           linear_residual_squares, linear_residual_squares_parallel,
                           physical_absmax_parallel, products, products_parallel, transverse_flux,
                           transverse_flux_parallel, shifted_column, shifted_column_parallel, weighted_pair,
                           weighted_pair_parallel, weighted_response_pairs, weighted_response_pairs_parallel)
from .solenoidal import SolenoidalBasis
from .space import ComplexArray, FourierSpace, RealArray


_PARALLEL_SPECTRAL_CELLS = 65_536


@njit(cache=True)
def _max_squared_modulus(values: ComplexArray) -> float:
    largest = 0.
    for z in values:
        squared = z.real*z.real+z.imag*z.imag
        if np.isnan(squared):
            return squared
        largest = max(largest, squared)
    return largest


@dataclass(frozen=True, kw_only=True)
class MHDState(State):
    """Real periodic samples with magnetic components in (2, ny, nx) order."""

    magnetic: RealArray


@dataclass
class MHDResponse:
    velocity: ComplexArray
    pressure: ComplexArray
    residual: float
    divergence_inf: float


class FourierMHD:
    """Paired (u, B) transverse coefficients in (2, 1, ny, nx//2+1) order."""

    def __init__(self, space: FourierSpace, nu: float, eta: float, *,
                 tolerance: float = 1e-10) -> None:
        if not np.isfinite([nu, eta, tolerance]).all() or min(nu, eta, tolerance) <= 0:
            raise ValueError('MHD diffusivities and tolerance must be finite and positive')
        self.space = space
        self.basis = SolenoidalBasis(space)
        self.nu = nu
        self.eta = eta
        self.tolerance = tolerance
        # Don't start a Numba thread pool by default on FFT-only runs.
        self._parallel_grid = (space.k2.size >= _PARALLEL_SPECTRAL_CELLS
                               and bool(getenv('NUMBA_NUM_THREADS')) and config.NUMBA_NUM_THREADS > 1)  # type: ignore[attr-defined]
        # The shared schemes multiply apply_K by model.nu.
        self._k = np.stack((space.k2, (eta/nu)*space.k2))[:, None]
        self._last_shift: tuple[float, float, RealArray, RealArray, bool] | None = None
        self._zero = np.zeros((2, *self.basis.shape), dtype=complex)
        self._zero.flags.writeable = False
        self.force: Callable[[float], ComplexArray] = self._evaluate_force
        self._constant_force: ComplexArray | None = None
        # Empty multiplier payload for the shared scheme. There is no pressure block.
        self._no_pressure = np.empty(0, dtype=complex)

    def _use_parallel(self) -> bool:
        return self._parallel_grid and get_num_threads() > 1

    def _evaluate_force(self, t: float) -> ComplexArray:
        return self._zero

    def stage_momentum(self) -> Momentum:
        return _MHDMomentum(self)

    def vector(self, state: MHDState) -> ComplexArray:
        values = np.stack((np.stack((state.u, state.v)), state.magnetic))
        return self.basis.compress(self.space.to_spectral(values), tolerance=self.tolerance)

    def state(self, t: float, velocity: ComplexArray, r: float = 0.) -> MHDState:
        # Accept existing vector-valued initial data at this boundary only.
        if velocity.shape == (2, 2, *self.space.spectral_shape):
            velocity = self.basis.compress(velocity, tolerance=self.tolerance)
        if velocity.shape != self._zero.shape:
            raise ValueError('Expected both MHD fields')
        fields = self.space._to_physical(self.basis.expand(velocity), overwrite=True)
        return MHDState(t, fields[0, 0], fields[0, 1], r, magnetic=fields[1])

    def combine(self, *terms: tuple[float, ComplexArray]) -> ComplexArray:
        coefficient, first = terms[0]
        if any(z.shape != first.shape for _, z in terms[1:]):
            raise ValueError('Cannot combine different Fourier layouts')
        rest = [(c, v) for c, v in terms[1:] if v is not self._zero or not np.isfinite(c)]
        if (rest and first.dtype == np.complex128 and first.flags.c_contiguous
                and all(v.dtype == first.dtype and v.shape == first.shape
                        and v.flags.c_contiguous for _, v in rest)):
            # Keep scalars and arrays in separate flat tuples for Numba's parallel argument lowering.
            next_scale, second = rest[0]
            remaining = rest[1:]
            kernel = (linear_combination_parallel
                      if (first.size >= 2*_PARALLEL_SPECTRAL_CELLS
                          and len(remaining) <= config.PARFOR_MAX_TUPLE_SIZE  # type: ignore[attr-defined]
                          and self._use_parallel())
                      else linear_combination)
            out = kernel(first.reshape(-1), float(coefficient), second.reshape(-1), float(next_scale),
                         tuple(float(c) for c, _ in remaining), tuple(v.reshape(-1) for _, v in remaining))
            return out.reshape(first.shape)
        total = np.multiply(coefficient, first, dtype=complex)
        for coefficient, value in rest:
            total += coefficient*value
        return total

    def apply_K(self, velocity: ComplexArray) -> ComplexArray:
        return self._k*velocity

    def apply_G(self, pressure: ComplexArray) -> ComplexArray:
        return self._zero

    def apply_D(self, velocity: ComplexArray) -> ComplexArray:
        if velocity.shape != self._zero.shape:
            raise ValueError('Expected paired MHD coordinates')
        s = self.space
        result = pyfftw.empty_aligned((2, *s.spectral_shape), dtype=np.complex128)
        divergence(velocity, s.kx, s.ky, self.basis.ex, self.basis.ey, result)
        return result

    def inner(self, left: ComplexArray, right: ComplexArray) -> float:
        s = self.space
        if left.shape != right.shape:
            raise ValueError("Cannot pair different Fourier layouts")
        if (left.shape == right.shape and left.shape[-2:] == s.spectral_shape
                and left.flags.c_contiguous and right.flags.c_contiguous):
            ny, nk = s.spectral_shape
            kernel = (weighted_pair_parallel
                      if left.size >= _PARALLEL_SPECTRAL_CELLS and self._use_parallel() else weighted_pair)
            return float(s.area*kernel(left.reshape(-1, ny, nk), right.reshape(-1, ny, nk), s.weights))
        return self.space.inner(left, right)

    def max_abs(self, field: ComplexArray) -> float:
        """The eliminated pressure is an empty field with zero norm."""
        if field.dtype == np.complex128 and field.flags.c_contiguous:
            largest = _max_squared_modulus(field.reshape(-1))
            # Keep hypot's behavior for NaN, overflow and subnormal magnitudes.
            if np.finfo(float).tiny <= largest <= np.finfo(float).max:
                return float(np.sqrt(largest))
        return float(np.max(np.abs(field), initial=0.))

    def physical_divergence_inf(self, velocity: ComplexArray) -> float:
        return float(np.max(self._physical_maxima(self.apply_D(velocity))))

    def _physical_maxima(self, coefficients: ComplexArray) -> RealArray:
        fields = self.space._to_physical(coefficients, overwrite=True)
        if self._use_parallel():
            points = self.space.nx*self.space.ny
            return physical_absmax_parallel(fields.reshape(-1, points)).reshape(fields.shape[:-2])
        np.abs(fields, out=fields)
        return np.max(fields, axis=(-2, -1))

    def _check_divergence(self, physical: float, velocity: ComplexArray) -> None:
        if not np.isfinite(physical) or (
                physical > self.tolerance and physical > self.tolerance*(1+self.max_abs(velocity))):
            raise RuntimeError(f'Fourier MHD joint divergence check failed: {physical}')

    def stage_divergences(self, velocity: ComplexArray) -> tuple[float, float]:
        divergence = self.apply_D(velocity)
        modal = self.max_abs(divergence)
        physical = float(np.max(self._physical_maxima(divergence)))
        self._check_divergence(physical, velocity)
        return physical, modal

    def nonlinear(self, velocity: ComplexArray) -> ComplexArray:
        """Dealiased momentum flux and antisymmetric magnetic flux."""
        s = self.space
        if velocity.shape != self._zero.shape:
            raise ValueError('Expected both MHD Fourier vector fields')
        parallel = self._use_parallel()
        physical = s._to_physical(self.basis.expand(velocity), overwrite=True)
        flux_samples = pyfftw.empty_aligned((3, *s.shape), dtype=np.float64)
        make_flux = products_parallel if parallel else products
        project = transverse_flux_parallel if parallel else transverse_flux
        make_flux(physical, flux_samples)
        return project(s._forward(flux_samples, normalize=False), s.kx, s.ky, self.basis.inverse_norm,
                       s.mask, 1./(s.nx*s.ny))

    def nonlinear_with_lifting(self, velocity: ComplexArray) -> tuple[ComplexArray, float]:
        return self.nonlinear(velocity), 0.

    def solve(self, rhs: ComplexArray, *, mass: float, viscosity: float) -> MHDResponse:
        return self._solve_responses((rhs,), mass, viscosity)[0]

    def _shift(self, mass: float, viscosity: float) -> tuple[RealArray, RealArray, bool]:
        cached = self._last_shift
        # The SDIRK stages share a diagonal shift only on an exact match.
        if cached is not None and mass == cached[0] and viscosity == cached[1]:
            return cached[2], cached[3], cached[4]
        if not np.isfinite([mass, viscosity]).all() or mass <= 0 or viscosity < 0:
            raise ValueError('MHD requires positive mass and nonnegative diffusion')
        diagonal = mass+viscosity*self._k
        with np.errstate(over='ignore'):
            inverse = np.reciprocal(diagonal[:, 0])
        safe = bool(np.isfinite(inverse).all())
        self._last_shift = mass, viscosity, diagonal, inverse, safe
        return diagonal, inverse, safe

    def _solve_responses(self, columns: Sequence[ComplexArray], mass: float,
                         viscosity: float) -> list[MHDResponse]:
        if not columns:
            return []
        diagonal, inverse, safe_inverse = self._shift(mass, viscosity)
        s = self.space
        div = pyfftw.empty_aligned((len(columns), 2, *s.spectral_shape), dtype=np.complex128)
        solutions = []
        limits = np.finfo(float)
        for i, rhs in enumerate(columns):
            rhs = np.asarray(rhs, dtype=np.complex128)
            if rhs.shape != self._zero.shape:
                raise ValueError('Expected both MHD Fourier vector fields')
            # The fused sweep checks finiteness and the retained band, not the
            # conjugate pairing of the self-conjugate Fourier columns.
            fused_check = safe_inverse and rhs.dtype == np.complex128 and rhs.flags.c_contiguous
            if not fused_check:
                self.basis.check(rhs)
            if safe_inverse:
                kernel = shifted_column_parallel if fused_check and self._use_parallel() else shifted_column
                velocity, rhs2, defect2, recheck = kernel(
                    rhs, diagonal[:, 0], inverse, s.kx, s.ky, self.basis.ex, self.basis.ey, s.mask, div[i])
                if fused_check:
                    if recheck:
                        self.basis.check(rhs)
                    else:
                        self.basis._check_real(rhs)
            else:
                velocity = rhs/diagonal
                div[i] = self.apply_D(velocity)
                rhs2 = defect2 = np.inf
            rhs_norm = np.sqrt(rhs2) if limits.tiny <= rhs2 <= limits.max else self.max_abs(rhs)
            if limits.tiny <= defect2 <= limits.max:
                defect_norm = np.sqrt(defect2)
            else:
                defect_norm = self.max_abs(diagonal*velocity-rhs)
            solutions.append((velocity, float(defect_norm/(1+rhs_norm))))

        # One batched inverse, but a separate full-grid check for each response.
        physical_maxima = self._physical_maxima(div)
        responses = []
        for (velocity, residual), maxima in zip(solutions, physical_maxima):
            physical = float(np.max(maxima))
            self._check_divergence(physical, velocity)
            if not np.isfinite(residual) or residual > self.tolerance:
                raise RuntimeError(f'Fourier MHD stage residual check failed: {residual}')
            responses.append(MHDResponse(velocity, self._no_pressure, residual, physical))
        return responses

    def solve_columns(self, columns: Sequence[ComplexArray], *, mass: float,
                      viscosity: float) -> list[SolveResult]:
        return list(self._solve_responses(columns, mass, viscosity))

    def solve_vector_columns(self, columns: Sequence[ComplexArray], *, mass: float,
                             viscosity: float) -> list[MHDResponse]:
        """Check unprojected Cartesian loads, including any longitudinal error.

        This diagnostic deliberately does not discard a small divergence by
        encoding the input. The integrator uses solve_columns exclusively.
        """
        diagonal, _, _ = self._shift(mass, viscosity)
        results = []
        for rhs in columns:
            if rhs.shape != (2, 2, *self.space.spectral_shape):
                raise ValueError('Expected both Cartesian MHD fields')
            for block in rhs:
                self.space.check_velocity(block)
            value = rhs/diagonal
            div = float(np.max(self._physical_maxima(self.space.divergence(value))))
            self._check_divergence(div, value)
            residual = self.max_abs(diagonal*value-rhs)/(1+self.max_abs(rhs))
            if not np.isfinite(residual) or residual > self.tolerance:
                raise RuntimeError(f'Fourier MHD stage residual check failed: {residual}')
            results.append(MHDResponse(value, self._no_pressure, residual, div))
        return results

    def stage(self, pressure: ComplexArray, residual: float, divergence_inf: float,
              r: float = 0., candidates: Sequence[float] = (),
              root_residuals: Sequence[float] = (), scalar_residual: float = 0., *,
              continuity_residual: float = float('nan')) -> Stage:
        return Stage(self._no_pressure.real, residual, divergence_inf, r,
                     list(candidates), list(root_residuals), scalar_residual, continuity_residual)

    def diagnostics(self, state: MHDState) -> dict[str, float]:
        return self.diagnostics_from_vector(state, self.vector(state))

    def diagnostics_from_vector(self, state: MHDState, z: ComplexArray) -> dict[str, float]:
        """Diagnose using the packed vector of this exact physical state."""
        u, b = z
        s = self.space
        result = self._field_diagnostics(z, state.r)
        result['dissipation'] = (self.nu*self.inner(u, s.k2*u)+self.eta*self.inner(b, s.k2*b))/s.area
        return result

    def _field_diagnostics(self, z: ComplexArray, r: float) -> dict[str, float]:
        s = self.space
        u, magnetic = z
        kinetic = .5*self.inner(u, u)/s.area
        magnetic_energy = .5*self.inner(magnetic, magnetic)/s.area
        div_u, div_b = self._physical_maxima(self.apply_D(z))
        total = kinetic+magnetic_energy
        return {'kinetic': kinetic, 'magnetic': magnetic_energy, 'total_energy': total,
                'modified_energy': total+.5*(r-1)**2/s.area,
                'divergence_inf': float(div_u), 'magnetic_divergence_inf': float(div_b), 'r': r}


class _MHDMomentum(Momentum):
    def __init__(self, model: FourierMHD) -> None:
        super().__init__(model)
        self._mhd = model

    def force_term(self, weights: np.ndarray, forces: list[Any], dt: float) -> tuple[float, Any]:
        constant = self._mhd._constant_force
        # Only a model-owned constant can be factored out of the stage sum.
        if constant is not None and all(load is constant for load in forces):
            return dt*float(sum(weights)), constant
        return super().force_term(weights, forces, dt)

    def pair_responses(self, load: ComplexArray, first: ComplexArray, second: ComplexArray
                       ) -> tuple[float, float]:
        space = self._mhd.space
        if all(z.shape == self._mhd._zero.shape and z.flags.c_contiguous for z in (load, first, second)):
            ny, nk = space.spectral_shape
            kernel = weighted_response_pairs_parallel if self._mhd._use_parallel() else weighted_response_pairs
            alpha, beta = kernel(load.reshape(-1, ny, nk), first.reshape(-1, ny, nk),
                                 second.reshape(-1, ny, nk), space.weights)
            return space.area*alpha, space.area*beta
        return super().pair_responses(load, first, second)

    def stage_linear_residual(self, velocity: ComplexArray, pressure: ComplexArray, rhs: ComplexArray,
                              convection: ComplexArray, *, shift: float, dt: float, response: float,
                              keep_linear: bool) -> tuple[ComplexArray | None, float]:
        model = self._mhd
        if all(z.dtype == np.complex128 and z.flags.c_contiguous and z.shape == model._zero.shape
               for z in (velocity, rhs, convection)):
            kernel = linear_residual_squares_parallel if model._use_parallel() else linear_residual_squares
            linear, d2, a2, b2 = kernel(
                velocity.reshape(2, 1, -1), model._k.reshape(model._k.shape[0], -1), rhs.reshape(2, 1, -1),
                convection.reshape(2, 1, -1), shift, response, keep_linear,
            )
            limits = np.finfo(float)
            if all(limits.tiny <= x <= limits.max for x in (d2, a2, b2)):
                return (linear.reshape(velocity.shape) if keep_linear else None,
                        float(np.sqrt(d2)/(1+np.sqrt(a2)+abs(response)*np.sqrt(b2))))
        # Match the public norm for zeros, NaNs, overflow and subnormal values.
        return super().stage_linear_residual(velocity, pressure, rhs, convection,
                                             shift=shift, dt=dt, response=response, keep_linear=keep_linear)
