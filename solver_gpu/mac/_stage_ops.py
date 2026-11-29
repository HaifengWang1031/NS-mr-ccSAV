"""Device operations used by the one shared SDIRK3-mr-ccSAV stage loop."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np

from solver.core import Stage, Trial
from solver.schemes.sdirk3_mrsav import _STAGE_TOLERANCE, _DeviceCorrection, _DeviceLoads, _DeviceResponses, _Term

from .._stage_arrays import combine, correct, dot

if TYPE_CHECKING:
    from .model import CudaMAC, _DeviceState

_STOKES_TOLERANCE = 1e-9


class _PendingStage(NamedTuple):
    pressure: cp.ndarray
    metrics: cp.ndarray
    divergence: cp.ndarray


class StageOps:
    def __init__(self, model: CudaMAC, initial: _DeviceState) -> None:
        self._model = model
        self.scalar = initial.scalar
        self.context = model._device

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        return self._model._stencils.nonlinear(velocity), 0.

    def force_term(self, weights: np.ndarray, dt: float) -> _Term:
        # The load is constant, so the same RK combination needs just one field read.
        return float(dt*sum(weights)), self._model._force

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> cp.ndarray:
        model = self._model
        loads = cp.empty((2, model.grid.size), dtype=cp.float64)
        f, adv = loads
        combine(*convection, out=adv)
        combine(*rhs, out=f)
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        model = self._model
        f, adv = loads
        velocity, pressure, _ = model._stokes.solve(loads, mass=1., viscosity=shift)
        _, checks = model._stencils.equation_checks(
            velocity, pressure, loads, mass=1., viscosity=shift, keep_linear=False,
        )
        return _DeviceResponses(_DeviceLoads(f, adv, checks), velocity[0], velocity[1], pressure[0], pressure[1])

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float = 0.) -> cp.ndarray:
        return self._model.grid.area*dot(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: float) -> _DeviceCorrection:
        adv = solved.loads.convection
        alpha = self.work(adv, solved.v)
        beta = self.work(adv, solved.w)
        scale = cp.sqrt(self.work(adv, adv)*self.work(solved.w, solved.w))
        return correct(predictor, dt, d, rhs, alpha, beta, scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, _PendingStage]:
        linear, physical = self._model._stencils.equation_checks(
            velocity[None, :], pressure[None, :, :], loads.rhs[None, :],
            mass=1., viscosity=shift, pressure_scale=dt,
            convection=loads.convection[None, :], response=response,
        )
        assert linear is not None
        res, div, vmax, finite = physical
        lin_res, lin_div, lin_vmax, lin_finite = loads.checks
        stage_ok = ((finite != 0.) & correction.valid & cp.isfinite(scalar_residual)
                    & (scalar_residual <= _STAGE_TOLERANCE) & (res <= _STAGE_TOLERANCE)
                    & (div <= _STAGE_TOLERANCE*(1.+vmax)))
        lin_ok = ((lin_finite != 0.) & (lin_res <= _STOKES_TOLERANCE)
                  & (lin_div <= _STOKES_TOLERANCE*(1.+lin_vmax)))
        metrics = cp.stack((predictor, correction.first, correction.r, correction.factor,
                            res, div, scalar_residual, stage_ok, lin_ok, lin_res, lin_div))
        return linear[0], _PendingStage(pressure, metrics, div)

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[_PendingStage]) -> Trial:
        # No field download here, including on a trial that the controller rejects.
        rows = cp.stack([stage.metrics for stage in stages]).get()
        records = []
        for stage, row in zip(stages, rows, strict=True):
            predictor, first, value, factor, res, div, scalar_res, ok, lin_ok, lin_res, lin_div = map(float, row)
            if not lin_ok:
                raise RuntimeError(f'CUDA Stokes residual={lin_res:.3e}, divergence={lin_div:.3e}')
            if not ok:
                raise RuntimeError(f'CUDA SAV stage residuals {res:.3e}, {scalar_res:.3e}, divergence {div:.3e}')
            records.append(Stage(stage.pressure, res, div, value,
                                 scalar_residual=scalar_res, continuity_residual=div,
                                 correction_predictor=predictor, corrections=[first, value], frozen_factor=factor))
        model = self._model
        values = model._stencils.diagnostics(velocity, r, linear, stages[-1].divergence, model._force)
        state = model._resident_state(t, velocity, records[-1].r, r, values)
        return Trial(state, records, embedded)
