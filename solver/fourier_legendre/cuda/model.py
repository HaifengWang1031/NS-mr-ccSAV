"""Device-resident pressure-driven channel. No CUDA import on a CPU-only checkout."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from solver.column_checks import ColumnChecks
from solver.fourier_legendre import ChannelState, FourierLegendreMHD
from solver.fourier_legendre._compact_fields import CompactTransforms
from solver.fourier_legendre._compact_modes import CompactModes
from solver.fourier_legendre.fields import Transforms
from solver.fourier_legendre.model import Response, diagnostics
from solver.fourier_legendre.space import Array

from solver.cuda.state import LegendreState

if TYPE_CHECKING:
    import cupy as cp

    from solver.schemes.device_stage import DeviceStage


class CudaFourierLegendreMHD:
    """Upload CPU eigenmodes once. Use shared SDIRK3-mr-ccSAV and joint PI control."""

    def __init__(self, cpu: FourierLegendreMHD, *, device: int = 0, graph: bool = True) -> None:
        if type(device) is not int or device < 0:
            raise ValueError('Expected a nonnegative CUDA device index')
        if cpu.force is not cpu._drive:
            raise ValueError('CUDA channel requires the constant pressure gradient')
        try:
            import cupy as cp

            from ._diagonal import CompactDeviceDiagonal, DeviceDiagonal
        except (ImportError, OSError) as exc:
            raise RuntimeError('CUDA Fourier–Legendre requires the gpu-fem environment') from exc
        self.cpu, self._cp, self._device = cpu, cp, cp.cuda.Device(device)
        self._owner = object()
        self.nu, self.size, self.tolerance = cpu.nu, cpu.size, cpu.tolerance
        with self._device:
            self.op: DeviceDiagonal
            self.transforms: Transforms
            if isinstance(cpu.modes, CompactModes):
                self.op = CompactDeviceDiagonal(cpu, graph)
                self.transforms = CompactTransforms(cpu.space, self.op, cpu.wall_amplitude, cpu.weight)
            else:
                self.op = DeviceDiagonal(cpu, graph)
                self.transforms = Transforms(cpu.space, cpu.modes, self.op, cpu.wall_amplitude, cpu.weight)
            self.drive_load = cp.asarray(cpu.drive_load)
            self.pressure = cp.empty(0, dtype=cp.float64)
            self.op.prepare(self.transforms, cpu.c, cpu.m)

    def _field(self, y: Array | cp.ndarray) -> cp.ndarray:
        cp = self._cp
        if (not isinstance(y, (np.ndarray, cp.ndarray)) or y.shape != (self.size,)
                or y.dtype.kind not in 'fiu'):
            raise ValueError('Expected a real packed channel vector')
        if isinstance(y, cp.ndarray) and y.device.id != self._device.id:
            raise ValueError('Wrong CUDA device')
        return cp.asarray(y, dtype=cp.float64, order='C', blocking=True)

    def initial(self) -> LegendreState:
        return self.upload_state(self.cpu.initial())

    def upload_state(self, state: ChannelState) -> LegendreState:
        return self.state(state.t, self.cpu.vector(state), state.r)

    def download_state(self, state: LegendreState) -> ChannelState:
        with self._device:
            return self.cpu.state(state.t, self.vector(state).get(), state.r)

    def state(self, t: float, velocity: Any, r: float = 0.) -> LegendreState:
        with self._device:
            y = self._field(velocity)
            if not np.isfinite([t, r]).all() or not self._finite_velocity(y):
                raise ValueError('Invalid CUDA channel state')
            return LegendreState(t, float(r), y, self._cp.asarray(float(r)), self._owner)

    def vector(self, state: LegendreState) -> cp.ndarray:
        if not isinstance(state, LegendreState) or state.owner is not self._owner:
            raise ValueError('Expected a state owned by this CUDA channel')
        return state.velocity

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(velocity).all())

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        from solver.cuda.stage_arrays import dot
        with self._device:
            return float(dot(left, right))

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from solver.cuda.stage_arrays import combine
        if not terms[0][1].size:
            return self.pressure
        with self._device:
            return combine(*terms)

    def nonlinear(self, velocity: cp.ndarray) -> cp.ndarray:
        with self._device:
            return self.op.nonlinear(self._field(velocity))

    def solve_columns(self, columns: Sequence[cp.ndarray], *, mass: float,
                      viscosity: float) -> list[Response]:
        if not columns:
            return []
        if (not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0
                or mass+viscosity == 0):
            raise ValueError('Invalid shift')
        with self._device:
            rhs = self._cp.stack([self._field(v) for v in columns])
            z, metrics = self.op.solve(rhs, mass, viscosity, self.tolerance)
            checks = metrics.get()
            batch = ColumnChecks.from_rows(checks)
            if not batch.valid.all():
                raise RuntimeError(f'CUDA channel per-column failure: {checks}')
            return [Response(z[i], self.pressure, float(batch.residual[i]), float(batch.divergence[i]))
                    for i in range(len(z))]

    def diagnostics(self, state: LegendreState) -> dict[str, float]:
        with self._device:
            return diagnostics(self.transforms, self.vector(state), self.nu, self.cpu.drive, state.r)

    def _sdirk3_mrsav_device(self, state: LegendreState) -> DeviceStage:
        from ._stage import StageOps
        self.vector(state)
        return StageOps(self, state)

    def close(self) -> None:
        with self._device:
            self.op.close()
