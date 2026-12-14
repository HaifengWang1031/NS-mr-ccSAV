"""Pressure-free device responses. The shared scheme owns the RK and SAV formulas."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cupy as cp
import numpy as np

from solver.core import Trial
from solver.fourier_legendre import FourierLegendreMHD
from solver.fourier_legendre.fields import Transforms
from solver.fourier_legendre.modes import Diagonal
from solver.schemes.sdirk3_mrsav import (
    _DeviceCorrection, _DeviceLoads, _DeviceResponses, _STAGE_TOLERANCE, _Term,
)
from .._stage_arrays import combine, correct, dot
from .._stage_summary import StageSummary, checked_stage_records
from ..spectral.model import _DeviceState
from ..spectral._woodbury_cuda import BatchBLAS, _PairGraph

if TYPE_CHECKING:
    from .model import CudaFourierLegendreMHD


class DeviceDiagonal(Diagonal):
    """Replay the three fixed-size maps. Shifts and input states remain dynamic."""

    def __init__(self, cpu: FourierLegendreMHD, graph: bool) -> None:
        super().__init__(cpu.space, cpu.modes, cpu.eta/cpu.nu, cp)
        self._blas = BatchBLAS() if graph else None
        self.graph = graph
        self._graphs: dict[int, _PairGraph] = {}
        self._stream = cp.cuda.get_current_stream()

    def matmul(self, left: Any, right: Any) -> Any:
        if self._blas is None:
            return left@right
        # CuPy rebinds the cuBLAS stream on every @, which is forbidden during
        # capture. Bind one private handle and use strided, row-major batches.
        self._blas.bind()
        shape = np.broadcast_shapes(left.shape[:-2], right.shape[:-2])

        def batch(a: cp.ndarray) -> cp.ndarray:
            matrix = a.shape[-2:]
            expanded = cp.broadcast_to(a, (*shape, *matrix))
            return cp.ascontiguousarray(expanded).reshape(1, -1, *matrix)

        out = self._blas.product(batch(left), batch(right))
        return out.reshape(*shape, *out.shape[-2:])

    def prepare(self, fields: Transforms, c: float, m: float) -> None:
        self._nonlinear = lambda v: fields.nonlinear(v, c, m)
        if self.graph:
            q = cp.zeros(self.size, dtype=cp.float64)
            self._graphs[0] = _PairGraph(self._nonlinear, q)
            for count in (1, 2):
                self._graphs[count] = _PairGraph(self._check_rows, cp.tile(q, count))

    def _check_rows(self, q: cp.ndarray) -> cp.ndarray:
        return cp.stack(super().checks(q)).ravel()

    def checks(self, vectors: Any) -> tuple[Any, Any]:
        count = vectors.size//self.size
        if count in self._graphs and cp.cuda.get_current_stream().ptr == self._stream.ptr:
            rows = self._graphs[count].solve(vectors.ravel()).reshape(2, count, 2)
            return rows[0], rows[1]
        return super().checks(vectors)

    def nonlinear(self, vector: cp.ndarray) -> cp.ndarray:
        if self._graphs and cp.cuda.get_current_stream().ptr == self._stream.ptr:
            return self._graphs[0].solve(vector)
        return self._nonlinear(vector)

    def close(self) -> None:
        self._stream.synchronize()
        self._graphs.clear()
        if self._blas is not None:
            self._blas.close()
            self._blas = None


class StageOps:
    def __init__(self, model: CudaFourierLegendreMHD, state: _DeviceState) -> None:
        self.model, self.context, self.scalar = model, model._device, state.scalar

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        return self.model.nonlinear(velocity), 0.

    def force_term(self, weights: np.ndarray, dt: float) -> _Term:
        return float(dt*sum(weights)), self.model.drive_load

    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> cp.ndarray:
        loads = cp.empty((2, self.model.size), dtype=cp.float64)
        combine(*rhs, out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        m = self.model
        y, checks = m.op.solve(loads, 1., shift, m.tolerance)
        return _DeviceResponses(_DeviceLoads(loads[0], loads[1], checks), y[0], y[1], m.pressure, m.pressure)

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float) -> cp.ndarray:
        return dot(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: float) -> _DeviceCorrection:
        load = solved.loads.convection
        scale = cp.sqrt(dot(load, load)*dot(solved.w, solved.w))
        return correct(predictor, dt, d, rhs, dot(load, solved.v), dot(load, solved.w), scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        linear = self.model.op.rates*velocity
        defect = combine((1., velocity), (shift, linear), (-1., loads.rhs), (response, loads.convection))
        scale = 1+cp.abs(loads.rhs).max()+cp.abs(response)*cp.abs(loads.convection).max()
        residual = cp.abs(defect).max()/scale
        modal, physical = self.model.op.checks(velocity)
        cont, div = modal.max(), physical.max()
        valid = (correction.valid & cp.isfinite(velocity).all()
                 & (residual <= _STAGE_TOLERANCE) & (scalar_residual <= _STAGE_TOLERANCE)
                 & (cp.maximum(cont, div) <= self.model.tolerance*(1+cp.abs(velocity).max())))
        checks = loads.checks
        row = StageSummary(predictor, correction.first, correction.r, correction.factor,
                           residual, div, scalar_residual, valid, cp.all(checks[:, 2]),
                           checks[:, 0].max(), checks[:, 1].max(), cont)
        return linear, row.pack()

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[cp.ndarray]) -> Trial:
        rows = cp.stack(stages).get()
        records = checked_stage_records(rows, [self.model.pressure]*len(stages),
                                        backend='CUDA Fourier–Legendre', equation='MHD')
        state = _DeviceState(t, records[-1].r, velocity, r, self.model._owner)
        return Trial(state, records, embedded)
