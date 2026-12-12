"""Weak FEM loads for the shared device SDIRK3-mr-ccSAV stage loop."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np

from solver.core import Trial
from solver.schemes.sdirk3 import C
from solver.schemes.sdirk3_mrsav import (
    _STAGE_TOLERANCE, _DeviceCorrection, _DeviceLoads, _DeviceResponses, _Term,
)

from .._stage_arrays import combine, correct, dot
from .._stage_summary import StageSummary, checked_stage_records

if TYPE_CHECKING:
    from .model import CudaFEM, _DeviceState


class _PendingStage(NamedTuple):
    pressure: cp.ndarray
    metrics: cp.ndarray


class StageOps:
    def __init__(self, model: CudaFEM, state: _DeviceState) -> None:
        self._model = model
        self.context = model._device
        self.scalar = state.scalar
        self._time = state.t
        self._forces: list[cp.ndarray] = []

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        return self._model._quadrature.convection_load(velocity), 0.

    def force_term(self, weights: np.ndarray, dt: float) -> _Term:
        model = self._model
        if model._force_at is None:
            return float(dt*sum(weights)), model._force
        time = self._time + float(C[len(self._forces)])*dt
        self._forces.append(model._force_load(model._force_at(time)))
        return dt, combine(*zip(weights, self._forces, strict=True))

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> cp.ndarray:
        # Only the first term is a velocity. Diffusion, force and convection are weak loads.
        stokes = self._model._stokes
        loads = cp.empty((2, stokes.n), dtype=cp.float64)
        weight, velocity = rhs[0]
        combine((weight, stokes.mass @ velocity), *rhs[1:], out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        return self._model._stokes.solve(loads, shift)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float = 0.) -> cp.ndarray:
        return dot(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: float) -> _DeviceCorrection:
        adv = solved.loads.convection
        return correct(predictor, dt, d, rhs, dot(adv, solved.v), dot(adv, solved.w), solved.loads.checks.scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, _PendingStage]:
        model = self._model
        ops, checks = model._stokes, loads.checks
        # Reapply the integral gauge after division by dt magnifies roundoff.
        pressure -= dot(ops.weights, pressure)/ops.area
        linear = ops.stiffness @ velocity
        defect = combine((1., ops.mass @ velocity), (shift, linear), (-dt, ops.bt @ pressure),
                         (-1., loads.rhs), (response, loads.convection))
        second, combined = ops.inverse_mass(checks.second_defect, defect)
        solve_error = cp.maximum(checks.residual, cp.abs(second).max()/(1+checks.bounds[1]))
        solve_ok = (checks.finite_divergence & (solve_error <= model.tolerance)
                    & (checks.constraint <= model.tolerance))
        residual = cp.abs(combined).max()/(1+checks.bounds[0]+cp.abs(response)*checks.bounds[1])
        # Taylor–Hood enforces weak continuity. The pointwise diagnostic need not vanish.
        continuity = cp.abs(ops.div @ velocity).max()
        physical = cp.abs(model._quadrature.divergence(velocity)).max()
        stage_ok = (correction.valid & cp.isfinite(physical) & (residual <= _STAGE_TOLERANCE)
                    & (scalar_residual <= _STAGE_TOLERANCE)
                    & (continuity <= _STAGE_TOLERANCE*(1+cp.abs(velocity).max())))
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=physical, continuity=continuity, scalar_residual=scalar_residual,
            stage_ok=stage_ok, solve_ok=solve_ok, solve_residual=solve_error, solve_constraint=checks.constraint,
        )
        return linear, _PendingStage(pressure, summary.pack())

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[_PendingStage]) -> Trial:
        from .model import _DeviceState

        rows = cp.stack([stage.metrics for stage in stages]).get()
        records = checked_stage_records(rows, (stage.pressure for stage in stages),
                                        backend='CUDA FEM', constraint='continuity or gauge')
        state = _DeviceState(t, records[-1].r, velocity, r, self._model._owner)
        return Trial(state, records, embedded)
