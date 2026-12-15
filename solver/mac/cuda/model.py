"""Explicit CUDA-resident execution of the homogeneous no-slip MAC model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from solver.core import Stage, State
from solver.mac.grid import Array, MACGrid

from solver.cuda.state import DeviceState

if TYPE_CHECKING:
    import cupy as cp

    from solver.schemes.device_stage import DeviceStage


@dataclass(frozen=True, slots=True)
class _DeviceState(DeviceState):
    diagnostic_values: cp.ndarray | None = None


class CudaMAC:
    """Single-device FP64 MAC; use with the shared ``SDIRK3MRSAV`` scheme.

    ``force`` is a constant host vector in ``MACGrid.pack`` order (or zero).
    Device states are opaque and belong to this model. Use the explicit
    transfer methods to start from or export to the standard host MAC layout.
    """

    def __init__(self, grid: MACGrid, nu: float, *, force: Array | None = None,
                 device: int = 0) -> None:
        if not np.isfinite(nu) or nu <= 0:
            raise ValueError('nu must be positive and finite')
        if type(device) is not int or device < 0:
            raise ValueError('device must be a nonnegative CUDA device index')
        if force is not None:
            if not isinstance(force, np.ndarray) or force.shape != (grid.size,):
                raise ValueError('force must be a constant packed host MAC vector')
            if np.iscomplexobj(force) or not np.isfinite(force).all():
                raise ValueError('force must be real and finite')
        try:
            import cupy as cp
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaMAC requires CuPy CUDA 12; install the gpu extra') from exc
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise RuntimeError('CudaMAC could not initialize the CUDA driver') from exc
        if device >= count:
            raise RuntimeError(f'CUDA device {device} is unavailable ({count} visible)')

        self.grid = grid
        self.nu = float(nu)
        self._cp = cp
        self._device = cp.cuda.Device(device)
        self._owner = object()
        try:
            from ._stencils import MACStencils
            from ._stokes import WallStokes

            with self._device:
                self._force = (cp.zeros(grid.size, dtype=cp.float64) if force is None
                               else cp.asarray(force, dtype=cp.float64))
                self._stencils = MACStencils(grid, self.nu)
                self._stokes = WallStokes(grid)
                # Construction enqueues the wall tables and the constant load.
                # The first trial can start on an unrelated non-blocking stream.
                cp.cuda.get_current_stream().synchronize()
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaMAC could not load the CUDA 12 runtime libraries') from exc

    def upload_state(self, state: State) -> _DeviceState:
        """Upload a host MAC state, preserving its time and auxiliary scalar."""
        if not isinstance(state.u, np.ndarray) or not isinstance(state.v, np.ndarray):
            raise ValueError('upload_state requires NumPy face arrays')
        if np.iscomplexobj(state.u) or np.iscomplexobj(state.v):
            raise ValueError('initial face velocities must be real')
        packed = self.grid.pack(state.u, state.v)
        if not np.isfinite(packed).all() or not np.isfinite([state.t, state.r]).all():
            raise ValueError('initial state must be finite')
        with self._device:
            return self.state(float(state.t), self._cp.asarray(packed, dtype=self._cp.float64), float(state.r))

    def download_state(self, state: _DeviceState) -> State:
        """Export velocity, time and SAV scalar in the standard host MAC layout."""
        with self._device:
            packed = self.vector(state).get()
        u, v = self.grid.unpack(packed)
        return State(state.t, u, v, state.r)

    def download_stage_pressure(self, stage: Stage) -> Array:
        """Export one stage's increment multiplier, not physical endpoint pressure."""
        p = stage.pressure
        if (not isinstance(p, self._cp.ndarray) or p.device.id != self._device.id
                or p.dtype != self._cp.float64 or p.shape != (self.grid.ny, self.grid.nx)):
            raise ValueError('expected a CUDA stage pressure on this model device and grid')
        with self._device:
            return p.get()

    def _resident_state(self, t: float, velocity: cp.ndarray, r: float, scalar: cp.ndarray,
                        diagnostic_values: cp.ndarray | None) -> _DeviceState:
        return _DeviceState(t, r, velocity, scalar, self._owner, diagnostic_values)

    def _sdirk3_mrsav_device(self, state: _DeviceState) -> DeviceStage:
        from ._stage_ops import StageOps

        self.vector(state)  # Reject a foreign state before dispatching a kernel.
        return StageOps(self, state)

    def vector(self, state: _DeviceState) -> cp.ndarray:
        if not isinstance(state, _DeviceState) or state.owner is not self._owner:
            raise ValueError('expected a device state from this CudaMAC model')
        return state.velocity

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> _DeviceState:
        if (not isinstance(velocity, self._cp.ndarray) or velocity.device.id != self._device.id
                or velocity.shape != (self.grid.size,) or velocity.dtype != self._cp.float64
                or not velocity.flags.c_contiguous):
            raise ValueError('expected a contiguous FP64 MAC vector on this model device')
        with self._device:
            scalar = self._cp.asarray(r, dtype=self._cp.float64)
        return self._resident_state(t, velocity, r, scalar, None)

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from solver.cuda.stage_arrays import combine

        with self._device:
            return combine(*terms)

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        from solver.cuda.stage_arrays import dot

        with self._device:
            return self.grid.area*float(dot(left, right))

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(velocity).all())

    def diagnostics(self, state: _DeviceState) -> dict[str, float]:
        velocity = self.vector(state)
        with self._device:
            values = state.diagnostic_values
            if values is None:
                linear, checks = self._stencils.equation_checks(
                    velocity[None, :], None, None, mass=0., viscosity=0.,
                )
                assert linear is not None
                values = self._stencils.diagnostics(velocity, state.scalar, linear[0], checks[1], self._force)
            host_values = values.get()
        return dict(zip(self._stencils.DIAGNOSTIC_KEYS, map(float, host_values), strict=True))
