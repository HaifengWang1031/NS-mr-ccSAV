"""Weak FEM loads for the shared device SDIRK3-mr-ccSAV stage loop."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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
from solver.cuda.state import DeviceState
from solver.cuda.streams import solver_stream

if TYPE_CHECKING:
    from .model import CudaFEM


class StageOps:
    def __init__(self, model: CudaFEM, state: DeviceState) -> None:
        self._model = model
        self.context = self._trial_context()
        self.scalar = state.scalar
        force_at = model._force_at
        self.forcing = (StageForcing(model._force) if force_at is None else
                        StageForcing(sample=lambda t, _: model._force_load(force_at(t))))

    @contextmanager
    def _trial_context(self) -> Iterator[None]:
        # The mass factor is created during setup. Both Stokes and mass solves
        # must keep that same stream through every stage, including retries.
        with self._model._device, solver_stream(self._model._solver_stream):
            yield

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        return self._model._quadrature.convection_load(velocity), 0.

    def combine_into(self, out: cp.ndarray, *terms: WeightedTerm) -> None:
        combine(*terms, out=out)

    def pack_loads(self, rhs: tuple[WeightedTerm, ...], convection: list[WeightedTerm]) -> cp.ndarray:
        # Only the first term is a velocity. Diffusion, force and convection are weak loads.
        stokes = self._model._stokes
        loads = cp.empty((2, stokes.n), dtype=cp.float64)
        weight, velocity = rhs[0]
        combine((weight, stokes.mass @ velocity), *rhs[1:], out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> DeviceResponses:
        return self._model._stokes.solve(loads, shift)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float = 0.) -> cp.ndarray:
        return dot(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: DeviceResponses, lifting: float) -> DeviceCorrection:
        adv = solved.loads.convection
        return correct(predictor, dt, d, rhs, dot(adv, solved.v), dot(adv, solved.w), solved.loads.checks.scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: DeviceLoads,
              predictor: cp.ndarray, correction: DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, PendingStage]:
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
        stage_ok = (correction.valid & cp.isfinite(physical) & (residual <= STAGE_TOLERANCE)
                    & (scalar_residual <= STAGE_TOLERANCE)
                    & (continuity <= STAGE_TOLERANCE*(1+cp.abs(velocity).max())))
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=physical, continuity=continuity, scalar_residual=scalar_residual,
            stage_ok=stage_ok, solve_ok=solve_ok, solve_residual=solve_error, solve_constraint=checks.constraint,
        )
        return linear, PendingStage(pressure, summary.pack())

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[PendingStage]) -> Trial:
        records = download_stage_records(stages, backend='CUDA FEM', constraint='continuity or gauge')
        state = DeviceState(t, records[-1].r, velocity, r, self._model._owner)
        return Trial(state, records, embedded)
