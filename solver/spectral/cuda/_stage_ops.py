"""Legendre operations in the shared resident SDIRK3-mr-SAV trial."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import cupy as cp

from solver.column_checks import ColumnChecks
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
from ._layout import StageFields

if TYPE_CHECKING:
    from .model import _LegendreFields


class _Convection(NamedTuple):
    coefficients: cp.ndarray
    weak: cp.ndarray


class StageOps:
    def __init__(self, model: _LegendreFields, state: LegendreState) -> None:
        self._model = model
        self.context = model._device
        self.scalar = state.scalar
        self.forcing = (StageForcing(model._force) if model._force_at is None else
                        StageForcing(sample=lambda t, retain: model._eval_force(t, retain=retain)))

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return self._model._quadrature.nonlinear(velocity)

    def pack_loads(self, rhs: tuple[WeightedTerm, ...], convection: list[WeightedTerm]) -> cp.ndarray:
        loads = cp.empty((2, 2*self._model.modes), dtype=cp.float64)
        combine(*rhs, out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> DeviceResponses:
        model = self._model
        weak = model._stokes.mass(loads)
        velocity, pressure, checks = model._solve_load(weak, mass=1., viscosity=shift, with_boundary_data=True)
        return DeviceResponses(DeviceLoads(loads[0], _Convection(loads[1], weak[1]), checks),
                                velocity[0], velocity[1], pressure[0], pressure[1])

    def combine_into(self, out: cp.ndarray, *terms: WeightedTerm) -> None:
        combine(*terms, out=out)

    def work(self, load: _Convection, velocity: cp.ndarray, lifting: cp.ndarray | float) -> cp.ndarray:
        paired = dot(load.weak, velocity)
        return paired if self._model._lifting is None else paired+lifting

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: DeviceResponses, lifting: cp.ndarray | float) -> DeviceCorrection:
        adv = solved.loads.convection
        alpha = self.work(adv, solved.v, lifting)
        beta = dot(adv.weak, solved.w)
        weak_response = self._model._stokes.mass(solved.w)
        scale = cp.sqrt(dot(adv.weak, adv.coefficients)*dot(weak_response, solved.w))
        return correct(predictor, dt, d, rhs, alpha, beta, scale)

    def _check_fields(self, fields: StageFields) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Re-evaluate both the coefficient equation and every continuity row."""
        model = self._model
        ops = model._stokes
        velocity, rhs, adv, pressure, shift, dt, response = fields
        # The two banded mass sweeps are independent. Launch them as one batch.
        weak = cp.stack((ops.stiffness(velocity), ops.gradient(pressure)))
        linear, gradient = ops.inverse_mass(weak)
        continuity = ops.divergence(velocity)
        if model._lifting is not None:
            _, div, strong = model._lifting
            linear += strong
            continuity += div
        constraints = continuity[model._first_constraint:]
        cont = cp.max(cp.abs(constraints)) if constraints.size else cp.zeros(())
        defect = combine((1., velocity), (shift, linear), (dt, gradient), (-1., rhs), (response, adv))
        residual = cp.max(cp.abs(defect))/(1+cp.max(cp.abs(rhs))+cp.abs(response)*cp.max(cp.abs(adv)))
        return linear, residual, cont, cp.max(cp.abs(velocity))

    def _packed_check(self, packed: cp.ndarray) -> cp.ndarray:
        fields = StageFields.unpack(packed, 2*self._model.modes)
        linear, *metrics = self._check_fields(fields)
        return cp.concatenate((linear, cp.stack(metrics)))

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: DeviceLoads,
              predictor: cp.ndarray, correction: DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, PendingStage]:
        fields = StageFields(velocity, loads.rhs, loads.convection.coefficients, pressure, shift, dt, response)
        execution = self._model._stage_checks
        if execution is None:
            linear, residual, cont, max_velocity = self._check_fields(fields)
        else:
            with execution:
                result = execution.replay(self._packed_check, fields.pack(cp))
            linear = result[:velocity.size]
            residual, cont, max_velocity = result[velocity.size:]
        # The quadrature owns its dense and parity-folded physical divergence paths.
        divergence = self._model._quadrature.divergence_inf(velocity)
        stage_ok = (correction.valid & cp.isfinite(residual) & cp.isfinite(scalar_residual)
                    & cp.isfinite(cont) & cp.isfinite(divergence)
                    & (residual <= STAGE_TOLERANCE) & (scalar_residual <= STAGE_TOLERANCE)
                    & (cont <= STAGE_TOLERANCE*(1+max_velocity)))
        checks = ColumnChecks.from_rows(loads.checks).worst()
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=divergence, continuity=cont, scalar_residual=scalar_residual,
            stage_ok=stage_ok, solve_ok=checks.valid,
            solve_residual=checks.residual, solve_constraint=checks.constraint,
        )
        return linear, PendingStage(pressure, summary.pack())

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[PendingStage]) -> Trial:
        records = download_stage_records(stages, backend='CUDA spectral')
        final = records[-1]
        state = LegendreState(t, final.r, velocity, r, self._model._owner, final.divergence_inf)
        return Trial(state, records, embedded)
