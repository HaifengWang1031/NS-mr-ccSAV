"""Pressure-free device responses. The shared scheme owns the RK and SAV formulas."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp

from solver.core import Trial
from solver.schemes.device_stage import (
    STAGE_TOLERANCE,
    DeviceCorrection,
    DeviceLoads,
    DeviceResponses,
    StageForcing,
    WeightedTerm,
)

from solver.cuda.stage_arrays import combine, correct, dot
from solver.cuda.stage_summary import PendingStage, StageSummary, download_stage_records
from solver.cuda.state import LegendreState

if TYPE_CHECKING:
    from .model import CudaFourierLegendreMHD


class StageOps:
    def __init__(self, model: CudaFourierLegendreMHD, state: LegendreState) -> None:
        self.model, self.context, self.scalar = model, model._device, state.scalar
        self.forcing = StageForcing(model.drive_load)

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        return self.model.nonlinear(velocity), 0.

    def pack_loads(self, rhs: tuple[WeightedTerm, ...], convection: list[WeightedTerm]) -> cp.ndarray:
        loads = cp.empty((2, self.model.size), dtype=cp.float64)
        combine(*rhs, out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> DeviceResponses:
        m = self.model
        y, checks = m.op.solve_checked(loads, 1., shift, m.tolerance)
        return DeviceResponses(DeviceLoads(loads[0], loads[1], checks), y[0], y[1], m.pressure, m.pressure)

    def combine_into(self, out: cp.ndarray, *terms: WeightedTerm) -> None:
        combine(*terms, out=out)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float) -> cp.ndarray:
        return dot(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: DeviceResponses, lifting: float) -> DeviceCorrection:
        load = solved.loads.convection
        scale = cp.sqrt(dot(load, load)*dot(solved.w, solved.w))
        return correct(predictor, dt, d, rhs, dot(load, solved.v), dot(load, solved.w), scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: DeviceLoads,
              predictor: cp.ndarray, correction: DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, PendingStage]:
        linear = self.model.op.rates*velocity
        defect = combine((1., velocity), (shift, linear), (-1., loads.rhs), (response, loads.convection))
        scale = 1+cp.abs(loads.rhs).max()+cp.abs(response)*cp.abs(loads.convection).max()
        residual = cp.abs(defect).max()/scale
        modal, physical = self.model.op.checks(velocity)
        cont, div = modal.max(), physical.max()
        valid = (correction.valid & cp.isfinite(velocity).all()
                 & (residual <= STAGE_TOLERANCE) & (scalar_residual <= STAGE_TOLERANCE)
                 & (cp.maximum(cont, div) <= self.model.tolerance*(1+cp.abs(velocity).max())))
        checks = loads.checks.worst()
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=div, continuity=cont, scalar_residual=scalar_residual,
            stage_ok=valid, solve_ok=checks.valid,
            solve_residual=checks.residual, solve_constraint=checks.constraint,
        )
        return linear, PendingStage(pressure, summary.pack())

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[PendingStage]) -> Trial:
        records = download_stage_records(stages, backend='CUDA Fourier–Legendre', equation='MHD')
        state = LegendreState(t, records[-1].r, velocity, r, self.model._owner)
        return Trial(state, records, embedded)
