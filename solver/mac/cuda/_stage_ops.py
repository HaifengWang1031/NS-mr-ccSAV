"""Device operations used by the one shared SDIRK3-mr-ccSAV stage loop."""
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

if TYPE_CHECKING:
    from .model import CudaMAC, _DeviceState

_STOKES_TOLERANCE = 1e-9


class StageOps:
    def __init__(self, model: CudaMAC, initial: _DeviceState) -> None:
        self._model = model
        self.scalar = initial.scalar
        self.context = model._device
        self.forcing = StageForcing(model._force)

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        return self._model._stencils.nonlinear(velocity), 0.

    def combine_into(self, out: cp.ndarray, *terms: WeightedTerm) -> None:
        combine(*terms, out=out)

    def pack_loads(self, rhs: tuple[WeightedTerm, ...], convection: list[WeightedTerm]) -> cp.ndarray:
        model = self._model
        loads = cp.empty((2, model.grid.size), dtype=cp.float64)
        f, adv = loads
        combine(*convection, out=adv)
        combine(*rhs, out=f)
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> DeviceResponses:
        model = self._model
        f, adv = loads
        velocity, pressure, _ = model._stokes.solve(loads, mass=1., viscosity=shift)
        _, checks = model._stencils.equation_checks(
            velocity, pressure, loads, mass=1., viscosity=shift, keep_linear=False,
        )
        return DeviceResponses(DeviceLoads(f, adv, checks), velocity[0], velocity[1], pressure[0], pressure[1])

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float = 0.) -> cp.ndarray:
        return self._model.grid.area*dot(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: DeviceResponses, lifting: float) -> DeviceCorrection:
        adv = solved.loads.convection
        alpha = self.work(adv, solved.v)
        beta = self.work(adv, solved.w)
        scale = cp.sqrt(self.work(adv, adv)*self.work(solved.w, solved.w))
        return correct(predictor, dt, d, rhs, alpha, beta, scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: DeviceLoads,
              predictor: cp.ndarray, correction: DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, PendingStage]:
        linear, physical = self._model._stencils.equation_checks(
            velocity[None, :], pressure[None, :, :], loads.rhs[None, :],
            mass=1., viscosity=shift, pressure_scale=dt,
            convection=loads.convection[None, :], response=response,
        )
        assert linear is not None
        res, div, vmax, finite = physical
        lin_res, lin_div, lin_vmax, lin_finite = loads.checks
        stage_ok = ((finite != 0.) & correction.valid & cp.isfinite(scalar_residual)
                    & (scalar_residual <= STAGE_TOLERANCE) & (res <= STAGE_TOLERANCE)
                    & (div <= STAGE_TOLERANCE*(1.+vmax)))
        lin_ok = ((lin_finite != 0.) & (lin_res <= _STOKES_TOLERANCE)
                  & (lin_div <= _STOKES_TOLERANCE*(1.+lin_vmax)))
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=res, divergence=div, scalar_residual=scalar_residual,
            stage_ok=stage_ok, solve_ok=lin_ok, solve_residual=lin_res, solve_constraint=lin_div,
        )
        return linear[0], PendingStage(pressure, summary.pack(), div)

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[PendingStage]) -> Trial:
        # No field download here, including on a trial that the controller rejects.
        records = download_stage_records(stages, backend='CUDA', constraint='divergence')
        model = self._model
        values = model._stencils.diagnostics(velocity, r, linear, stages[-1].divergence, model._force)
        state = model._resident_state(t, velocity, records[-1].r, r, values)
        return Trial(state, records, embedded)
