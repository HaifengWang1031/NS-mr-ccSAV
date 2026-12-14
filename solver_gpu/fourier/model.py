"""CUDA-resident doubly periodic Fourier models for SDIRK3-mr-SAV."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from solver.core import Stage, State
from solver.fourier import FourierSpace, MHDState

if TYPE_CHECKING:
    import cupy as cp

    from ._stage_ops import StageOps

_Real = NDArray[np.float64]
_Spectrum = NDArray[np.complex128]
# A host callback is also permitted; only its coefficient vector is uploaded.
type _Force = _Spectrum | cp.ndarray | Callable[[float], _Spectrum | cp.ndarray]


@dataclass(frozen=True, slots=True)
class _Resident:
    t: float
    r: float
    spectrum: cp.ndarray
    scalar: cp.ndarray
    owner: object
    divergences: tuple[float, ...] | None = None


@dataclass(slots=True)
class _Solution:
    velocity: cp.ndarray
    pressure: cp.ndarray
    residual: float
    divergence_inf: float


class _Periodic(ABC):
    def __init__(self, space: FourierSpace, nu: float, *, device: int, tolerance: float,
                 is_mhd: bool) -> None:
        if not np.isfinite([nu, tolerance]).all() or min(nu, tolerance) <= 0:
            raise ValueError('Require positive finite viscosity and tolerance')
        if type(device) is not int or device < 0:
            raise ValueError('device must be a nonnegative CUDA device index')
        try:
            import cupy as cp

            from ._operators import Operators
        except (ImportError, OSError) as exc:
            raise RuntimeError('CUDA Fourier requires the CUDA 12 gpu extra') from exc
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise RuntimeError('CUDA Fourier could not initialize the CUDA driver') from exc
        if device >= count:
            raise RuntimeError(f'CUDA device {device} is unavailable ({count} visible)')
        self.space, self.nu, self.tolerance = space, float(nu), float(tolerance)
        self._cp, self._device = cp, cp.cuda.Device(device)
        self._is_mhd = is_mhd
        self._owner = object()
        self._cartesian = ((2, 2) if is_mhd else (2,)) + space.spectral_shape
        self._shape = ((2, 1) if is_mhd else (1,)) + space.spectral_shape
        self._constant: cp.ndarray | None = None
        self._force_at: Callable[[float], _Spectrum | cp.ndarray] | None = None
        self._damping: cp.ndarray
        with self._device:
            self._ops = Operators(space)

    def _spectrum(self, array: cp.ndarray, *, cartesian: bool = False) -> cp.ndarray:
        shape = self._cartesian if cartesian else self._shape
        if (not isinstance(array, self._cp.ndarray) or array.device.id != self._device.id
                or array.shape != shape or array.dtype != self._cp.complex128
                or not array.flags.c_contiguous):
            raise ValueError(f'Expected contiguous complex128 Fourier coefficients of shape {shape} on this device')
        return array

    def _force_field(self, field: _Spectrum | cp.ndarray, *, retain: bool) -> cp.ndarray:
        cp = self._cp
        if isinstance(field, np.ndarray):
            # The callback can immediately refill its host buffer.
            array = cp.asarray(field, dtype=cp.complex128, order='C', blocking=True)
        else:
            array = self._spectrum(field, cartesian=True)
            if retain and not self._is_mhd:
                array = array.copy()
        self._spectrum(array, cartesian=True)
        if self._is_mhd:
            # Compress only after checking the original force, on every callback.
            return self._ops.compress(array, self.tolerance)
        self._ops.validate(array)
        return array

    def _set_force(self, force: _Force | None) -> None:
        if callable(force):
            self._force_at = force
        elif force is not None:
            with self._device:
                self._constant = self._force_field(force, retain=True)

    def _force(self, t: float, *, retain: bool = False) -> cp.ndarray | None:
        return self._constant if self._force_at is None else self._force_field(self._force_at(t), retain=retain)

    def upload_state(self, state: State) -> _Resident:
        """Upload real collocated [y,x] samples; apply the same strict filter as the CPU model."""
        fields: tuple[_Real, ...] = (state.u, state.v)
        if self._is_mhd:
            if not isinstance(state, MHDState) or not isinstance(state.magnetic, np.ndarray) \
                    or state.magnetic.shape != (2, *self.space.shape):
                raise ValueError('Expected a Fourier MHDState with two magnetic components')
            fields += (state.magnetic[0], state.magnetic[1])
        if (not all(isinstance(a, np.ndarray) and a.shape == self.space.shape
                    and not np.iscomplexobj(a) and np.isfinite(a).all() for a in fields)
                or not np.isfinite([state.t, state.r]).all()):
            raise ValueError('Expected real finite periodic samples with this grid, time and SAV scalar')
        with self._device:
            physical = self._cp.asarray(np.stack(fields), dtype=self._cp.float64, blocking=True)
            z = self._ops.to_spectral(physical).reshape(self._cartesian)
            z = self._ops.compress(z, self.tolerance)
            return self._resident(float(state.t), z, float(state.r))

    def download_state(self, state: _Resident) -> State:
        """Export in the corresponding CPU Fourier state layout."""
        with self._device:
            z = self.vector(state)
            physical = self._ops.to_physical(self._ops.expand(z), overwrite=True).get()
        if self._is_mhd:
            return MHDState(state.t, physical[0, 0], physical[0, 1], state.r, magnetic=physical[1])
        return State(state.t, physical[0], physical[1], state.r)

    def download_stage_pressure(self, stage: Stage) -> _Real:
        """Export the real NS incremental multiplier; MHD has no pressure array."""
        p = stage.pressure
        shape = (0,) if self._is_mhd else self.space.spectral_shape
        cp = self._cp
        if (not isinstance(p, cp.ndarray) or p.device.id != self._device.id
                or p.shape != shape or p.dtype != cp.complex128):
            raise ValueError('Expected Fourier stage pressure on this model device and space')
        with self._device:
            return p.real.get() if self._is_mhd else self._ops.to_physical(p).get()

    def _resident(self, t: float, z: cp.ndarray, r: float, scalar: cp.ndarray | None = None,
                  divergences: tuple[float, ...] | None = None) -> _Resident:
        if scalar is None:
            scalar = self._cp.asarray(r, dtype=self._cp.float64)
        assert scalar is not None
        return _Resident(t, r, z, scalar, self._owner, divergences)

    def vector(self, state: _Resident) -> cp.ndarray:
        if not isinstance(state, _Resident) or state.owner is not self._owner:
            raise ValueError('Expected a resident state owned by this CUDA Fourier model')
        return state.spectrum

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> _Resident:
        with self._device:
            z = self._spectrum(velocity)
            self._ops.validate(z, coordinates=True)
            return self._resident(t, z, r)

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from ._stage_ops import combine

        if any(z.shape != terms[0][1].shape for _, z in terms[1:]):
            raise ValueError('Cannot combine different Fourier layouts')
        with self._device:
            return combine(*terms)

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        with self._device:
            return float(self._ops.inner(self._spectrum(left), self._spectrum(right)))

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(self._spectrum(velocity)).all())

    def _sdirk3_mrsav_device(self, state: _Resident) -> StageOps:
        from ._stage_ops import StageOps

        self.vector(state)
        return StageOps(self, state)

    def _nonlinear(self, z: cp.ndarray) -> cp.ndarray:
        from ._nonlinear import mhd, navier_stokes

        return mhd(self._ops, z) if self._is_mhd else navier_stokes(self._ops, z, coordinates=True)

    def nonlinear(self, velocity: cp.ndarray) -> cp.ndarray:
        with self._device:
            z = self._spectrum(velocity)
            self._ops.validate(z, coordinates=True)
            return self._nonlinear(z)

    def solve(self, rhs: cp.ndarray, *, mass: float, viscosity: float) -> _Solution:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def solve_columns(self, columns: Sequence[cp.ndarray], *, mass: float, viscosity: float) -> list[_Solution]:
        from ._stage_ops import response_checks

        if (not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0
                or (mass == 0 and (viscosity == 0 or self._is_mhd))):
            raise ValueError('Invalid shifted periodic response coefficients')
        if not columns:
            if self._is_mhd:
                return []
            raise ValueError('At least one Stokes RHS required')
        cp = self._cp
        with self._device:
            rhs = cp.stack([self._spectrum(z, cartesian=not self._is_mhd) for z in columns])
            self._ops.validate(rhs, coordinates=self._is_mhd)
            if mass == 0 and bool(cp.any(cp.max(cp.abs(rhs[..., 0, 0]), axis=1)
                                         > 1e-13*(1+cp.max(cp.abs(rhs), axis=(1, 2, 3))))):
                raise ValueError('Steady periodic Stokes requires zero-mean forcing')
            z, p = self._ops.response(rhs, self._damping, mass=mass, viscosity=viscosity, is_mhd=self._is_mhd)
            residual, physical, valid = response_checks(self, z, p, rhs, mass, viscosity)
            values = cp.stack((residual, physical, valid), axis=1).get()
            result = []
            for field, pressure, (r, div, ok) in zip(z, p, values, strict=True):
                if not ok:
                    raise RuntimeError(f'CUDA Fourier momentum/divergence check failed: {r:.3e}, {div:.3e}')
                result.append(_Solution(field, pressure, float(r), float(div)))
            return result

    @abstractmethod
    def _diagnostic_values(self, state: _Resident, z: cp.ndarray, force: cp.ndarray | None,
                           div: tuple[float, ...]) -> dict[str, float]:
        """Evaluate each physical model's node diagnostics."""

    def diagnostics(self, state: _Resident) -> dict[str, float]:
        cp = self._cp
        z = self.vector(state)
        with self._device:
            div = state.divergences
            if div is None:
                magnitude = self._ops.physical_max(self._ops.coordinate_divergence(z), overwrite=True)
                div = tuple(map(float, cp.atleast_1d(magnitude).get()))
            return self._diagnostic_values(state, z, self._force(state.t), div)


class CudaFourier(_Periodic):
    """Periodic Navier–Stokes; force coefficients are band limited Cartesian loads."""

    def __init__(self, space: FourierSpace, nu: float, *, force: _Force | None = None,
                 device: int = 0, tolerance: float = 1e-10) -> None:
        super().__init__(space, nu, device=device, tolerance=tolerance, is_mhd=False)
        self._damping = self._ops.k2
        self._set_force(force)

    def cartesian_nonlinear(self, full: cp.ndarray) -> cp.ndarray:
        """Unconstrained vector input for validating the skew operator."""
        from ._nonlinear import navier_stokes

        with self._device:
            self._ops.validate(self._spectrum(full, cartesian=True))
            return navier_stokes(self._ops, full)

    def _diagnostic_values(self, state: _Resident, z: cp.ndarray, force: cp.ndarray | None,
                           div: tuple[float, ...]) -> dict[str, float]:
        cp, ops = self._cp, self._ops
        curl = -cp.sqrt(ops.k2)*z[0]
        k = .5*ops.inner(z, z)
        h1 = ops.inner(z, self._damping*z)
        power = ops.inner(ops.encode(force), z) if force is not None else 0.
        values = cp.stack((k, h1, .5*ops.inner(curl, curl), cp.asarray(power), z[0,0,0].real, z[0,0,0].imag)).get()
        kinetic, seminorm, enstrophy, work, u, v = map(float, values)
        return {'kinetic': kinetic, 'modified_energy': kinetic+.5*(state.r-1)**2,
                'h1_seminorm_squared': seminorm, 'r': state.r, 'divergence_inf': div[0],
                'mean_u': u, 'mean_v': v, 'power': work, 'enstrophy': enstrophy,
                'dissipation': self.nu*seminorm}


class _MHD(_Periodic):
    def solve_vector_columns(self, columns: Sequence[cp.ndarray], *, mass: float,
                             viscosity: float) -> list[_Solution]:
        """Check unprojected Cartesian loads, retaining any longitudinal error."""
        if not np.isfinite([mass, viscosity]).all() or mass <= 0 or viscosity < 0:
            raise ValueError('Invalid shifted MHD coefficients')
        if not columns:
            return []
        cp, ops = self._cp, self._ops
        with self._device:
            rhs = cp.stack([self._spectrum(z, cartesian=True) for z in columns])
            ops.validate(rhs)
            z, p = ops.response(rhs, self._damping, mass=mass, viscosity=viscosity, is_mhd=True)
            axes = (1, 2, 3, 4)
            defect = (mass+viscosity*self._damping)*z-rhs
            residual = cp.max(cp.abs(defect), axis=axes)/(1+cp.max(cp.abs(rhs), axis=axes))
            div = cp.max(ops.physical_max(ops.divergence(z), overwrite=True), axis=1)
            scale = 1+cp.max(cp.abs(z), axis=axes)
            metrics = cp.stack((residual, div, scale), axis=1).get()
            if (not np.isfinite(metrics).all() or np.any(metrics[:, 0] > self.tolerance)
                    or np.any(metrics[:, 1] > self.tolerance*metrics[:, 2])):
                raise RuntimeError('CUDA Fourier momentum/divergence check failed')
            return [_Solution(u, q, float(r), float(d)) for u, q, (r, d, _) in zip(z, p, metrics, strict=True)]


    def _base_diagnostics(self, state: _Resident, div: tuple[float, ...], kinetic: float,
                          magnetic: float) -> dict[str, float]:
        total = kinetic+magnetic
        return {'kinetic': kinetic, 'magnetic': magnetic, 'total_energy': total,
                'modified_energy': total+.5*(state.r-1)**2/self.space.area,
                'divergence_inf': div[0], 'magnetic_divergence_inf': div[1], 'r': state.r}


class CudaFourierMHD(_MHD):
    """Periodic resistive MHD with independent velocity and magnetic diffusion."""

    def __init__(self, space: FourierSpace, nu: float, eta: float, *, device: int = 0,
                 tolerance: float = 1e-10) -> None:
        if not np.isfinite(eta) or eta <= 0:
            raise ValueError('Require positive finite magnetic diffusivity')
        super().__init__(space, nu, device=device, tolerance=tolerance, is_mhd=True)
        self.eta = float(eta)
        with self._device:
            k2 = self._ops.k2
            self._damping = self._cp.stack((k2, (eta/nu)*k2))[:, None]

    def _diagnostic_values(self, state: _Resident, z: cp.ndarray, force: cp.ndarray | None,
                           div: tuple[float, ...]) -> dict[str, float]:
        pair, area = self._ops.inner, self.space.area
        u, b = z
        values = self._cp.stack((.5*pair(u,u)/area, .5*pair(b,b)/area,
                                 self.nu*pair(z, self._damping*z)/area)).get()
        kinetic, magnetic, dissipation = map(float, values)
        return {**self._base_diagnostics(state, div, kinetic, magnetic), 'dissipation': dissipation}


class CudaForcedFourierMHD(_MHD):
    """Periodic MHD with the CPU model's biharmonic, inverse and drag damping."""

    def __init__(self, space: FourierSpace, nu_plus: float, nu_minus: float, *, force: _Force,
                 drag: float = 0., device: int = 0, tolerance: float = 1e-10) -> None:
        if not np.isfinite([nu_minus, drag]).all() or min(nu_minus, drag) < 0:
            raise ValueError('Require finite nonnegative inverse damping and drag')
        super().__init__(space, nu_plus, device=device, tolerance=tolerance, is_mhd=True)
        self.nu_minus, self.drag = float(nu_minus), float(drag)
        with self._device:
            self._small = nu_plus*self._ops.k2**2
            self._large = nu_minus*self._ops.inverse_k2**2
            self._damping = ((self._small+self._large+drag)/nu_plus)[None, None]
        self._set_force(force)

    def _diagnostic_values(self, state: _Resident, z: cp.ndarray, force: cp.ndarray | None,
                           div: tuple[float, ...]) -> dict[str, float]:
        from ._reductions import forced_diagnostic_moments

        xp, ops = self._cp, self._ops
        assert force is not None
        moments = forced_diagnostic_moments(
            z, force, ops.kx, ops.ky, ops.inverse_k2, self._small, self._large,
            self.space.nx, has_inverse=self.nu_minus != 0.,
        )
        keys = ('kinetic', 'magnetic', 'power_u', 'power_B', 'potential_squared', 'power_Q',
                'dissipation_E_small', 'dissipation_Q_small', 'dissipation_E_large', 'dissipation_Q_large',
                'mean_u', 'mean_v', 'mean_Bx', 'mean_By')
        means = z[:, 0, 0, 0]
        values = xp.concatenate((moments, xp.stack((means.real, means.imag), axis=1).ravel())).get()
        host = dict(zip(keys, map(float, values), strict=True))
        result = {**self._base_diagnostics(state, div, host['kinetic'], host['magnetic']), **host}
        result['dissipation'] = result['dissipation_E_small']+result['dissipation_E_large']
        if self.drag:
            result['dissipation_E_drag'] = 2*self.drag*result['total_energy']
            result['dissipation_Q_drag'] = 2*self.drag*result['potential_squared']
            result['dissipation'] += result['dissipation_E_drag']
        result['power'] = result['power_u']+result['power_B']
        return result
