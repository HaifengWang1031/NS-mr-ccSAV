"""Weak MHD loads for one resident SDIRK3-mr-ccSAV trial."""
from __future__ import annotations

from typing import TYPE_CHECKING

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
    from .mhd import CudaLegendreMHD


# Fuse the fixed lifts, the three quadratic products and their Gauss weighting.
# The magnetic y input is the positive derivative of a, so negate it here.
weighted_fluxes = cp.ElementwiseKernel(
    'float64 uh, float64 vh, float64 bx, float64 ax, float64 weight, '
    'float64 gu, float64 gv, float64 background, float64 background_x',
    'float64 normal, float64 shear, float64 emf',
    '''
    const double u = uh + gu, v = vh + gv;
    const double total_bx = bx + background_x, by = background - ax;
    normal = .5 * weight * (u*u - v*v - total_bx*total_bx + ax*(ax - 2.*background));
    shear = weight * (u*v - total_bx*by);
    emf = weight * (u*by - v*total_bx);
    ''', 'legendre_mhd_weighted_fluxes',
)
lid_volume_work = cp.ElementwiseKernel(
    'float64 normal, float64 shear, float64 dn, float64 ds', 'float64 out',
    'out = normal*dn + shear*ds;', 'legendre_mhd_lid_volume_work',
)


class StageOps:
    def __init__(self, model: CudaLegendreMHD, state: LegendreState) -> None:
        self.model = model
        self.context = model._device
        self.scalar = state.scalar
        self.forcing = (StageForcing(model._force) if model._force_at is None else
                        StageForcing(sample=lambda t, _: model._force_load(t)))

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return self.model.nonlinear_with_lifting(velocity)

    def pack_loads(self, rhs: tuple[WeightedTerm, ...], convection: list[WeightedTerm]) -> cp.ndarray:
        loads = cp.empty((2, 3*self.model.modes), dtype=cp.float64)
        weight, velocity = rhs[0]
        combine((weight, self.model.mass(velocity)), *rhs[1:], out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> DeviceResponses:
        z, p, checks = self.model._responses(loads, 1., shift)
        return DeviceResponses(DeviceLoads(loads[0], loads[1], checks), z[0], z[1], p[0], p[1])

    def combine_into(self, out: cp.ndarray, *terms: WeightedTerm) -> None:
        combine(*terms, out=out)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: cp.ndarray | float) -> cp.ndarray:
        paired = dot(load, velocity)
        return paired if isinstance(lifting, float) and lifting == 0. else paired + lifting

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: DeviceResponses, lifting: cp.ndarray | float) -> DeviceCorrection:
        load = solved.loads.convection
        scale = cp.sqrt(dot(load, load)*dot(solved.w, solved.w))
        return correct(predictor, dt, d, rhs, self.work(load, solved.v, lifting), dot(load, solved.w), scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: DeviceLoads,
              predictor: cp.ndarray, correction: DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, PendingStage]:
        fields = StageFields(velocity, loads.rhs, loads.convection, pressure, shift, dt, response)
        result = self.model._graphs.run('stage', self._check_fields, fields.pack(cp))
        linear = result[:velocity.size]
        residual, cont, div, fields_ok = result[velocity.size:]
        valid = correction.valid & (fields_ok != 0) & (scalar_residual <= STAGE_TOLERANCE)
        checks = ColumnChecks.from_rows(loads.checks).worst()
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=div, continuity=cont, scalar_residual=scalar_residual,
            stage_ok=valid, solve_ok=checks.valid,
            solve_residual=checks.residual, solve_constraint=checks.constraint,
        )
        return linear, PendingStage(pressure, summary.pack())

    def _check_fields(self, packed: cp.ndarray) -> cp.ndarray:
        """Return the stiffness action and diagnostics of the full coupled stage."""
        model = self.model
        matmul = model._graphs.matmul
        velocity, rhs, convection, pressure, shift, dt, response = StageFields.unpack(packed, 3*model.modes)
        linear = model.apply_K(velocity, matmul=matmul)
        defect = combine((1., model.mass(velocity)), (shift, linear), (-1., rhs), (response, convection))
        defect[:model.cut] += dt*model._stokes.gradient(pressure)
        scale = 1+cp.abs(rhs).max()+cp.abs(response)*cp.abs(convection).max()
        residual = cp.abs(defect).max()/scale
        modal, physical = model._divergences(velocity, matmul=matmul)
        cont, div = modal.max(), physical.max()
        valid = (cp.isfinite(velocity).all() & cp.isfinite(pressure).all()
                 & (residual <= STAGE_TOLERANCE)
                 & (div <= model.tolerance*(1+cp.abs(velocity).max())))
        return cp.concatenate((linear, cp.stack((residual, cont, div, valid))))

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[PendingStage]) -> Trial:
        records = download_stage_records(stages, backend='CUDA Legendre', equation='MHD',
                                         constraint='constraint_ratio')
        state = LegendreState(t, records[-1].r, velocity, r, self.model._owner)
        return Trial(state, records, embedded)
