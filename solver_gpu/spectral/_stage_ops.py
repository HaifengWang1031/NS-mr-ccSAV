"""Legendre operations in the shared resident SDIRK3-mr-SAV trial."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np

from solver.core import Stage, Trial
from solver.schemes.sdirk3 import C, DHAT
from solver.schemes.sdirk3_mrsav import (
    _STAGE_TOLERANCE,
    _DeviceCorrection,
    _DeviceLoads,
    _DeviceResponses,
    _Term,
)

from .._stage_arrays import StageSummary, combine, correct, dot, stage_record

if TYPE_CHECKING:
    from .model import CudaSpectral, _DeviceState


class _Convection(NamedTuple):
    coefficients: cp.ndarray
    weak: cp.ndarray


class _PendingStage(NamedTuple):
    pressure: cp.ndarray
    metrics: cp.ndarray


class StageOps:
    def __init__(self, model: CudaSpectral, state: _DeviceState) -> None:
        self._model = model
        self.context = model._device
        self.scalar = state.scalar
        self._time = state.t
        self._forces: list[cp.ndarray] = []

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return self._model._quadrature.nonlinear(velocity)

    def force_term(self, weights: np.ndarray, dt: float) -> _Term:
        model = self._model
        if model._force_at is None:
            return float(dt*sum(weights)), model._force
        time = self._time + float(C[len(self._forces)])*dt
        self._forces.append(model._eval_force(time, retain=len(weights) < len(DHAT)))
        return dt, combine(*zip(weights, self._forces, strict=True))

    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> cp.ndarray:
        loads = cp.empty((2, 2*self._model.modes), dtype=cp.float64)
        combine(*rhs, out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        model = self._model
        weak = model._stokes.mass(loads)
        velocity, pressure, checks = model._solve_load(weak, mass=1., viscosity=shift, with_boundary_data=True)
        return _DeviceResponses(_DeviceLoads(loads[0], _Convection(loads[1], weak[1]), checks),
                                velocity[0], velocity[1], pressure[0], pressure[1])

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def work(self, load: _Convection, velocity: cp.ndarray, lifting: cp.ndarray | float) -> cp.ndarray:
        paired = dot(load.weak, velocity)
        return paired if self._model._lifting is None else paired+lifting

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: cp.ndarray | float) -> _DeviceCorrection:
        adv = solved.loads.convection
        alpha = self.work(adv, solved.v, lifting)
        beta = dot(adv.weak, solved.w)
        weak_response = self._model._stokes.mass(solved.w)
        scale = cp.sqrt(dot(adv.weak, adv.coefficients)*dot(weak_response, solved.w))
        return correct(predictor, dt, d, rhs, alpha, beta, scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, _PendingStage]:
        model = self._model
        ops = model._stokes
        linear = ops.inverse_mass(ops.stiffness(velocity))
        continuity = ops.divergence(velocity)
        if model._lifting is not None:
            _, div, strong = model._lifting
            linear += strong
            continuity += div
        divergence = model._quadrature.divergence_inf(velocity)
        cont = cp.max(cp.abs(continuity[1:])) if model.modes > 1 else cp.zeros(())
        gradient = ops.inverse_mass(ops.gradient(pressure))
        adv = loads.convection.coefficients
        defect = combine((1., velocity), (shift, linear), (dt, gradient), (-1., loads.rhs), (response, adv))
        residual = cp.max(cp.abs(defect))/(1+cp.max(cp.abs(loads.rhs))+cp.abs(response)*cp.max(cp.abs(adv)))
        max_velocity = cp.max(cp.abs(velocity))
        stage_ok = (correction.valid & cp.isfinite(residual) & cp.isfinite(scalar_residual)
                    & cp.isfinite(cont) & cp.isfinite(divergence)
                    & (residual <= _STAGE_TOLERANCE) & (scalar_residual <= _STAGE_TOLERANCE)
                    & (cont <= _STAGE_TOLERANCE*(1+max_velocity)))
        lin_res, lin_cont = cp.max(loads.checks[:, :2], axis=0)
        lin_valid = cp.all(loads.checks[:, 2])
        lin_ok = lin_valid & (lin_res <= 100*ops.tolerance) & (lin_cont <= 100*ops.tolerance)
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=divergence, continuity=cont, scalar_residual=scalar_residual,
            stage_ok=stage_ok, solve_ok=lin_ok, solve_residual=lin_res, solve_constraint=lin_cont,
        )
        return linear, _PendingStage(pressure, summary.pack())

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[_PendingStage]) -> Trial:
        from .model import _DeviceState

        rows = cp.stack([stage.metrics for stage in stages]).get()
        records: list[Stage] = []
        for stage, row in zip(stages, rows, strict=True):
            s = StageSummary(*map(float, row))
            if not s.solve_ok:
                raise RuntimeError(f'CUDA spectral Stokes residual={s.solve_residual:.3e}, '
                                   f'continuity={s.solve_constraint:.3e}')
            if not s.stage_ok:
                raise RuntimeError(f'CUDA spectral SAV stage residuals {s.residual:.3e}, {s.scalar_residual:.3e}, '
                                   f'continuity {s.continuity:.3e}')
            records.append(stage_record(s, stage.pressure))
        final = records[-1]
        state = _DeviceState(t, final.r, velocity, r, self._model._owner, final.divergence_inf)
        return Trial(state, records, embedded)
