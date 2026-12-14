"""Legendre operations in the shared resident SDIRK3-mr-SAV trial."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np

from solver.core import Trial
from solver.schemes.sdirk3 import C, DHAT
from solver.schemes.sdirk3_mrsav import (
    _STAGE_TOLERANCE,
    _DeviceCorrection,
    _DeviceLoads,
    _DeviceResponses,
    _Term,
)

from .._stage_arrays import combine, correct, dot
from .._stage_summary import StageSummary, checked_stage_records

if TYPE_CHECKING:
    from .model import _DeviceState, _LegendreFields


class _Convection(NamedTuple):
    coefficients: cp.ndarray
    weak: cp.ndarray


class _PendingStage(NamedTuple):
    pressure: cp.ndarray
    metrics: cp.ndarray


class StageFields(NamedTuple):
    """Replay inputs shared by the NS and MHD residual checks."""
    velocity: cp.ndarray
    rhs: cp.ndarray
    convection: cp.ndarray
    pressure: cp.ndarray
    shift: float | cp.ndarray
    dt: float | cp.ndarray
    response: cp.ndarray

    def pack(self) -> cp.ndarray:
        # Every trial supplies new time coefficients, including after rejection.
        return cp.concatenate((self.velocity, self.rhs, self.convection, self.pressure,
                               cp.full(1, self.shift), cp.full(1, self.dt), self.response.reshape(1)))

    @classmethod
    def unpack(cls, packed: cp.ndarray, size: int) -> StageFields:
        velocity, rhs, convection = packed[:3*size].reshape(3, size)
        return cls(velocity, rhs, convection, packed[3*size:-3], *packed[-3:])


class StageOps:
    def __init__(self, model: _LegendreFields, state: _DeviceState) -> None:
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

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, _PendingStage]:
        fields = StageFields(velocity, loads.rhs, loads.convection.coefficients, pressure, shift, dt, response)
        execution = self._model._stage_checks
        if execution is None:
            linear, residual, cont, max_velocity = self._check_fields(fields)
        else:
            with execution:
                result = execution.replay(self._packed_check, fields.pack())
            linear = result[:-3]
            residual, cont, max_velocity = result[-3:]
        # The quadrature owns its dense and parity-folded physical divergence paths.
        divergence = self._model._quadrature.divergence_inf(velocity)
        stage_ok = (correction.valid & cp.isfinite(residual) & cp.isfinite(scalar_residual)
                    & cp.isfinite(cont) & cp.isfinite(divergence)
                    & (residual <= _STAGE_TOLERANCE) & (scalar_residual <= _STAGE_TOLERANCE)
                    & (cont <= _STAGE_TOLERANCE*(1+max_velocity)))
        lin_res, lin_cont = cp.max(loads.checks[:, :2], axis=0)
        lin_ok = cp.all(loads.checks[:, 2])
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
        records = checked_stage_records(rows, (stage.pressure for stage in stages),
                                        backend='CUDA spectral')
        final = records[-1]
        state = _DeviceState(t, final.r, velocity, r, self._model._owner, final.divergence_inf)
        return Trial(state, records, embedded)
