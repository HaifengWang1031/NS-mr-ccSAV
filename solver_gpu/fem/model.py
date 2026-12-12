"""Single-GPU P2/P1 Navier–Stokes with homogeneous no-slip boundary data."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from solver.core import Stage, State
from solver.fem import FEMModel, MeshSpace, Space
from solver.fem.space import Array

from ._assembly import VelocityLayout

if TYPE_CHECKING:
    import cupy as cp

    from ._stage_ops import StageOps


@dataclass(frozen=True, slots=True)
class _DeviceState:
    t: float
    r: float
    velocity: cp.ndarray
    scalar: cp.ndarray
    owner: object


class CudaFEM:
    """Advance a closed Taylor–Hood flow with the shared SDIRK3MRSAV scheme.

    Constant and time-dependent forces use the CPU model's free Riesz coefficients.
    CPU assembly fixes the mesh and basis. Device states keep the same free DOF
    ordering and remain on one GPU until explicitly downloaded.
    """

    def __init__(self, space: Space | MeshSpace, nu: float, *,
                 force: Array | Callable[[float], Array | cp.ndarray] | None = None,
                 device: int = 0, tolerance: float = 1e-9) -> None:
        if not isinstance(space, (Space, MeshSpace)):
            raise TypeError('CudaFEM requires a closed Space or MeshSpace')
        if not np.isfinite(nu) or nu <= 0 or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('nu and tolerance must be positive and finite')
        if type(device) is not int or device < 0:
            raise ValueError('device must be a nonnegative CUDA device index')
        try:
            import cupy as cp

            from ._quadrature import DeviceQuadrature
            from ._stokes import Stokes
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaFEM requires the gpu-fem extra with CUDA 12 and cuDSS') from exc
        if device >= cp.cuda.runtime.getDeviceCount():
            raise RuntimeError(f'CUDA device {device} is unavailable')
        self.space, self.nu, self.tolerance = space, float(nu), float(tolerance)
        self._device = cp.cuda.Device(device)
        self._owner = object()
        self._cp = cp
        self._closed = False
        # Reuse assembly and full-field conversion. No CPU LU is built or used.
        host = FEMModel(space, nu, mass_backend='cg', fem_load_mode='weak')
        self._layout = VelocityLayout(host)
        self._n = len(host.free_dofs)
        self._force_at = force if callable(force) else None
        with self._device:
            self._quadrature = DeviceQuadrature(host)
            self._stokes = Stokes(host, self._quadrature)
            self._force = (cp.zeros(self._n, dtype=cp.float64) if force is None or callable(force)
                           else self._force_load(force))

    def _force_load(self, value: Array | cp.ndarray) -> cp.ndarray:
        cp = self._cp
        if isinstance(value, cp.ndarray):
            self._check_vector(value, self._n)
            return self._stokes.mass @ value
        if (not isinstance(value, np.ndarray) or value.shape != (self._n,)
                or np.iscomplexobj(value) or not np.isfinite(value).all()):
            raise ValueError('Expected a finite force in free P2 velocity order')
        return self._stokes.mass @ cp.asarray(value, dtype=cp.float64, blocking=True)

    def close(self) -> None:
        """Release the cuDSS resources before discarding this model."""
        if not self._closed:
            with self._device:
                self._stokes.close()
            self._closed = True

    def performance_metrics(self) -> dict[str, int]:
        return dict(stokes_factorizations=self._stokes.factorizations, stokes_solves=self._stokes.solves)

    def _check_vector(self, value: cp.ndarray, size: int) -> None:
        cp = self._cp
        if (not isinstance(value, cp.ndarray) or value.shape != (size,) or value.device.id != self._device.id
                or value.dtype != cp.float64 or not value.flags.c_contiguous):
            raise ValueError('Expected a contiguous FP64 coefficient vector on this device')

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> _DeviceState:
        self._check_vector(velocity, self._n)
        if not np.isfinite([t, r]).all():
            raise ValueError('State time and scalar must be finite')
        with self._device:
            return _DeviceState(float(t), float(r), velocity, self._cp.asarray(float(r)), self._owner)

    def vector(self, state: _DeviceState) -> cp.ndarray:
        if not isinstance(state, _DeviceState) or state.owner is not self._owner:
            raise ValueError('Expected a state belonging to this CudaFEM model')
        return state.velocity

    def upload_state(self, state: State) -> _DeviceState:
        if not isinstance(state, State):
            raise ValueError('Expected a real CPU P2 state')
        with self._device:
            return self.state(state.t, self._cp.asarray(self._layout.pack(state)), state.r)

    def download_state(self, state: _DeviceState) -> State:
        with self._device:
            velocity = self.vector(state).get()
        return self._layout.unpack(state.t, velocity, state.r)

    def download_stage_pressure(self, stage: Stage) -> Array:
        self._check_vector(stage.pressure, self._stokes.weights.size)
        with self._device:
            return stage.pressure.get()

    def _sdirk3_mrsav_device(self, state: _DeviceState) -> StageOps:
        from ._stage_ops import StageOps

        if self._closed:
            raise RuntimeError('CudaFEM solver was closed')
        self.vector(state)
        return StageOps(self, state)

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from .._stage_arrays import combine

        with self._device:
            return combine(*terms)

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        from .._stage_arrays import dot

        with self._device:
            return float(dot(left, self._stokes.mass @ right))

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(velocity).all())

    def diagnostics(self, state: _DeviceState) -> dict[str, float]:
        from .._stage_arrays import dot

        cp = self._cp
        velocity = self.vector(state)
        with self._device:
            div = self._quadrature.divergence(velocity)
            kinetic = .5*dot(velocity, self._stokes.mass @ velocity)
            values = cp.stack((kinetic, kinetic+.5*(state.scalar-1.)**2, cp.abs(div).max(),
                               cp.sqrt(cp.sum(div*div*self._quadrature.weights)),
                               cp.abs(self._stokes.div @ velocity).max(),
                               dot(velocity, self._stokes.stiffness @ velocity), state.scalar)).get()
        names = ('kinetic', 'modified_energy', 'divergence_inf', 'divergence_l2',
                 'continuity_residual', 'h1_seminorm_squared', 'r')
        return dict(zip(names, map(float, values), strict=True))
