"""CUDA-resident single-element Legendre discretisation."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from solver.core import Stage, State
from solver.spectral.assembly import Space
from solver.spectral.lifting import LidLifting
from solver.spectral.mass import TensorMass
from solver.spectral.solenoidal_lifting import SolenoidalLid

if TYPE_CHECKING:
    import cupy as cp

    from ._solenoidal import CurlStokes
    from ._stage_ops import StageOps
    from ._stokes import Stokes
    from ._woodbury_cuda import BatchExecution

Array = NDArray[np.float64]
_DIAGNOSTICS = ('kinetic', 'modified_energy', 'divergence_inf', 'h1_seminorm_squared')


@dataclass(frozen=True, slots=True)
class _DeviceState:
    t: float
    r: float  # Host mirror for the shared adaptive controller.
    velocity: cp.ndarray
    scalar: cp.ndarray
    owner: object
    physical_divergence: float | None = None


@dataclass(slots=True)
class _Solution:
    velocity: cp.ndarray
    pressure: cp.ndarray
    residual: float
    divergence_inf: float


class _LegendreFields:
    """Full velocity fields and transport shared by the two Legendre pressure spaces."""

    _stokes: Stokes | CurlStokes
    _stage_checks: BatchExecution | None = None
    _first_constraint: int
    _extra: str

    def __init__(self, space: Space, nu: float, *, force: Array | Callable[[float], Array | cp.ndarray] | None,
                 dealias: int, lifting: LidLifting | SolenoidalLid | None, device: int,
                 solenoidal: bool = False) -> None:
        if not np.isfinite(nu) or nu <= 0:
            raise ValueError('nu must be positive and finite')
        if (type(space.size) is not int or space.size < 1 or not np.isfinite([space.lx, space.ly]).all()
                or min(space.lx, space.ly) <= 0):
            raise ValueError('expected a positive Legendre size and finite positive side lengths')
        if dealias < 3:
            raise ValueError('dealias must be at least 3')
        if type(device) is not int or device < 0:
            raise ValueError('device must be a nonnegative CUDA device index')
        try:
            import cupy as cp
        except (ImportError, OSError) as exc:
            raise RuntimeError(f'{type(self).__name__} requires CuPy CUDA 12 and the {self._extra} extra') from exc
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise RuntimeError(f'{type(self).__name__} could not initialize the CUDA driver') from exc
        if device >= count:
            raise RuntimeError(f'CUDA device {device} is unavailable ({count} visible)')

        self.space = space
        self.pressure_space = space
        self.nu = float(nu)
        self.quadrature_extra = max(dealias, (3*(space.size+1)+2)//2 - space.size)
        self._cp = cp
        self._device = cp.cuda.Device(device)
        self._owner = object()
        self._force_at = force if callable(force) else None
        self._lifting: tuple[cp.ndarray, cp.ndarray, cp.ndarray] | None = None
        try:
            from ._quadrature import Quadrature

            with self._device:
                self._force = (self._field(force) if force is not None and not callable(force)
                               else cp.zeros(2*self.modes, dtype=cp.float64))
                self._quadrature = Quadrature(space, self.quadrature_extra, lifting, solenoidal=solenoidal)
        except (ImportError, OSError) as exc:
            raise RuntimeError(f'{type(self).__name__} could not load the CUDA 12 runtime libraries') from exc

    def _set_lifting(self, lifting: LidLifting | SolenoidalLid | None) -> None:
        if lifting is not None:
            x, y, continuity = lifting.loads()
            weak = self._cp.asarray(np.concatenate((x.ravel(), y.ravel())))
            self._lifting = weak, self._cp.asarray(continuity.ravel()), self._stokes.inverse_mass(weak)

    @property
    def modes(self) -> int:
        return self.space.velocity_dofs

    def _device_vector(self, value: cp.ndarray) -> cp.ndarray:
        if (not isinstance(value, self._cp.ndarray) or value.device.id != self._device.id
                or value.dtype != self._cp.float64 or value.shape != (2*self.modes,)
                or not value.flags.c_contiguous):
            raise ValueError('expected a contiguous FP64 Legendre vector on this CUDA device')
        return value

    def _field(self, value: Array | cp.ndarray, *, blocking: bool = False) -> cp.ndarray:
        if isinstance(value, self._cp.ndarray):
            return self._device_vector(value)
        if (not isinstance(value, np.ndarray) or value.shape != (2*self.modes,)
                or np.iscomplexobj(value) or not np.isfinite(value).all()):
            raise ValueError('expected a finite real packed Legendre vector')
        return self._cp.asarray(value, dtype=self._cp.float64, blocking=blocking)

    def _eval_force(self, time: float, *, retain: bool) -> cp.ndarray:
        assert self._force_at is not None
        sample = self._force_at(time)
        # A callback may fill and return the same buffer on its next call.
        # Host samples are already copied; wait before handing the CPU back.
        field = self._field(sample, blocking=True)
        return field.copy() if retain and isinstance(sample, self._cp.ndarray) else field

    def upload_state(self, state: State) -> _DeviceState:
        """Upload a CPU Legendre state in [x mode, y mode] order."""
        shape = (self.space.size, self.space.size)
        if (not isinstance(state.u, np.ndarray) or not isinstance(state.v, np.ndarray)
                or state.u.shape != shape or state.v.shape != shape
                or not np.isfinite([state.t, state.r]).all()):
            raise ValueError('expected a host Legendre state for this space with finite time and scalar')
        with self._device:
            velocity = self._field(np.concatenate((state.u.ravel(), state.v.ravel())))
            return self.state(float(state.t), velocity, float(state.r))

    def download_state(self, state: _DeviceState) -> State:
        with self._device:
            u, v = self.vector(state).get().reshape(2, self.space.size, self.space.size)
        return State(state.t, u, v, state.r)

    def download_stage_pressure(self, stage: Stage) -> Array:
        """Export the flat zero-mean stage pressure, not a physical endpoint pressure."""
        p = stage.pressure
        if (not isinstance(p, self._cp.ndarray) or p.device.id != self._device.id
                or p.dtype != self._cp.float64 or p.shape != (self.pressure_space.velocity_dofs,)):
            raise ValueError('expected a CUDA Legendre stage pressure on this device and space')
        with self._device:
            return p.get()

    def vector(self, state: _DeviceState) -> cp.ndarray:
        if not isinstance(state, _DeviceState) or state.owner is not self._owner:
            raise ValueError(f'expected a device state from this {type(self).__name__} model')
        return state.velocity

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> _DeviceState:
        with self._device:
            return _DeviceState(t, r, self._field(velocity), self._cp.asarray(r, dtype=self._cp.float64), self._owner)

    def _sdirk3_mrsav_device(self, state: _DeviceState) -> StageOps:
        from ._stage_ops import StageOps

        self.vector(state)
        return StageOps(self, state)

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from .._stage_arrays import combine

        with self._device:
            return combine(*terms)

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        from .._stage_arrays import dot

        with self._device:
            left, right = self._device_vector(left), self._device_vector(right)
            return float(dot(self._stokes.mass(left), right))

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(velocity).all())

    def project(self, function: Callable[[Array, Array], Array], extra: int = 3) -> Array:
        """Prepare CPU modal coefficients for an analytic field before uploading."""
        return TensorMass(self.space).solve(self.space.load(function, extra=extra))

    def _solve_load(self, load: cp.ndarray, *, mass: float, viscosity: float,
                    with_boundary_data: bool) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        raise NotImplementedError

    def solve(self, rhs: cp.ndarray, *, mass: float, viscosity: float,
              with_boundary_data: bool = True) -> _Solution:
        """Solve shifted Stokes for one resident coefficient vector."""
        return self._solve_columns([rhs], mass, viscosity, with_boundary_data)[0]

    def solve_columns(self, columns: Sequence[cp.ndarray], *, mass: float, viscosity: float) -> list[_Solution]:
        """Solve independent coefficient columns; only the first carries the wall lift."""
        return self._solve_columns(columns, mass, viscosity, True)

    def _solve_columns(self, columns: Sequence[cp.ndarray], mass: float, viscosity: float,
                       with_boundary_data: bool) -> list[_Solution]:
        if not columns:
            return []
        with self._device:
            packed = self._cp.stack([self._field(column) for column in columns])
            velocity, pressure, metrics = self._solve_load(
                self._stokes.mass(packed), mass=mass, viscosity=viscosity, with_boundary_data=with_boundary_data,
            )
            norms = self._cp.stack([self._quadrature.divergence_inf(v, with_boundary_data=with_boundary_data and i == 0)
                                    for i, v in enumerate(velocity)]).get()
            result = []
            for v, p, (residual, continuity, valid), physical in zip(velocity, pressure, metrics.get(), norms, strict=True):
                if not valid or not np.isfinite(physical):
                    raise RuntimeError(f'CUDA spectral Stokes residual={residual:.3e}, continuity={continuity:.3e}')
                result.append(_Solution(v, p, float(residual), float(physical)))
            return result

    def diagnostics(self, state: _DeviceState) -> dict[str, float]:
        velocity = self.vector(state)
        with self._device:
            if self._lifting is not None:
                values = self._cp.stack(self._quadrature.diagnostics(velocity, state.scalar)).get()
                return dict(zip(_DIAGNOSTICS, map(float, values), strict=True), r=state.r)

            # In the homogeneous space the integrals are exact Galerkin forms.
            from .._stage_arrays import dot

            kinetic = .5*dot(velocity, self._stokes.mass(velocity))
            energy = kinetic+.5*(state.scalar-1)**2
            h1 = dot(velocity, self._stokes.stiffness(velocity))
            if state.physical_divergence is None:
                divergence = self._quadrature.divergence_inf(velocity)
                values = self._cp.stack((kinetic, energy, divergence, h1)).get()
                return dict(zip(_DIAGNOSTICS, map(float, values), strict=True), r=state.r)
            k, e, h = map(float, self._cp.stack((kinetic, energy, h1)).get())
        return {'kinetic': k, 'modified_energy': e, 'divergence_inf': state.physical_divergence,
                'h1_seminorm_squared': h, 'r': state.r}


class CudaSpectral(_LegendreFields):
    """FP64 Legendre model for the shared SDIRK3MRSAV scheme on one CUDA device.

    Supply a fixed LidLifting or use homogeneous walls. A constant force is uploaded
    once; a time-dependent callable may return a CUDA coefficient vector or a NumPy
    vector (then explicitly copied per evaluation). Use upload_state/download_state
    at the boundary with the CPU coefficient layout.
    """

    _stokes: Stokes
    _first_constraint = 1  # The constant test is the removed pressure gauge.
    _extra = 'gpu'

    def __init__(self, space: Space, nu: float, *, force: Array | Callable[[float], Array | cp.ndarray] | None = None,
                 dealias: int = 8, lifting: LidLifting | None = None, device: int = 0,
                 tolerance: float = 1e-10, krylov_tolerance: float = 1e-12,
                 max_iterations: int = 200, cache_size: int = 4) -> None:
        if lifting is not None and (type(lifting) is not LidLifting or lifting.space != space):
            raise ValueError('lifting must be a fixed LidLifting for this Legendre space')
        super().__init__(space, nu, force=force, dealias=dealias, lifting=lifting, device=device)
        try:
            from ._stokes import Stokes

            with self._device:
                self._stokes = Stokes(space, tolerance=tolerance, krylov_tolerance=krylov_tolerance,
                                      max_iterations=max_iterations, cache_size=cache_size)
                self._set_lifting(lifting)
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaSpectral could not load the CUDA 12 runtime libraries') from exc

    def _solve_load(self, load: cp.ndarray, *, mass: float, viscosity: float,
                    with_boundary_data: bool) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        continuity = self._cp.zeros((len(load), self.modes), dtype=self._cp.float64)
        if with_boundary_data and self._lifting is not None:
            weak, div, _ = self._lifting
            load[0] -= viscosity*weak
            continuity[0] = -div
        return self._stokes.solve(load, continuity, mass=mass, viscosity=viscosity)


class CudaSolenoidalSpectral(_LegendreFields):
    """Full Legendre velocity with a curl-coordinate solve and recovered pressure.

    Initial fields store the homogeneous divergence-free part of the flow. The
    optional fixed SolenoidalLid contributes both components to the total field.
    Use 'direct' for cuDSS or 'woodbury' for batched parity blocks on the GPU.
    """

    _stokes: CurlStokes
    _first_constraint = 0  # Check all (n+2)^2 polynomial divergence coefficients.
    _extra = 'gpu-fem'

    def __init__(self, space: Space, nu: float, *, force: Array | Callable[[float], Array | cp.ndarray] | None = None,
                 dealias: int = 8, lifting: SolenoidalLid | None = None, device: int = 0,
                 tolerance: float = 1e-10, linear_solver: str = 'direct') -> None:
        if linear_solver not in ('direct', 'woodbury'):
            raise ValueError("linear_solver must be 'direct' or 'woodbury'")
        self.linear_solver = linear_solver
        if lifting is not None and (not isinstance(lifting, SolenoidalLid) or lifting.space != space):
            raise ValueError('Expected a SolenoidalLid on the same space')
        if space.size < 3:
            raise ValueError('Expected at least 3 Legendre velocity modes per direction')
        super().__init__(space, nu, force=force, dealias=dealias, lifting=lifting, device=device, solenoidal=True)
        self.pressure_space = Space(space.size+2, space.lx, space.ly)
        self._closed = False
        try:
            from ._solenoidal import CurlStokes
            from ._woodbury_cuda import BatchExecution

            with self._device:
                self._stokes = CurlStokes(space, tolerance, linear_solver)
                self._set_lifting(lifting)
                self._stage_checks = BatchExecution()
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaSolenoidalSpectral requires the gpu-fem extra') from exc

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> _DeviceState:
        if not np.isfinite([t, r]).all():
            raise ValueError('Expected finite time and scalar')
        state = super().state(t, velocity, r)
        cp = self._cp
        with self._device:
            magnitude = cp.max(cp.abs(state.velocity))
            divergence = cp.max(cp.abs(self._stokes.divergence(state.velocity)))
            if not bool(cp.isfinite(magnitude) & (divergence <= self._stokes.tolerance*(1.+magnitude))):
                raise ValueError('Expected a finite divergence-free velocity')
        return state

    def _solve_load(self, load: cp.ndarray, *, mass: float, viscosity: float,
                    with_boundary_data: bool) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        if self._closed:
            raise RuntimeError('CudaSolenoidalSpectral solver was closed')
        if with_boundary_data and self._lifting is not None:
            load[0] -= viscosity*self._lifting[0]
        return self._stokes.solve(load, mass=mass, viscosity=viscosity)

    def performance_metrics(self) -> dict[str, int]:
        system = self._stokes.reduced
        return dict(stokes_factorizations=system.factorizations, stokes_solves=system.solves)

    def close(self) -> None:
        """Release the captured flux workspace and the linear solver."""
        with self._device:
            self._quadrature.close()
            if self._stage_checks is not None:
                self._stage_checks.close()
            self._stokes.reduced.close()
        self._closed = True
