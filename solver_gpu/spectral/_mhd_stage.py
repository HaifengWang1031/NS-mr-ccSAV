"""Weak MHD loads for one resident SDIRK3-mr-ccSAV trial."""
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
from ._stage_ops import StageFields
from .model import _DeviceState

if TYPE_CHECKING:
    from .mhd import CudaLegendreMHD


# Fuse the fixed lifts, the three quadratic products and their Gauss weighting.
# The magnetic y input is the positive derivative of a, so negate it here.
weighted_fluxes = cp.ElementwiseKernel(
    'float64 uh, float64 vh, float64 bx, float64 ax, float64 weight, '
    'float64 gu, float64 gv, float64 background',
    'float64 normal, float64 shear, float64 emf',
    '''
    const double u = uh + gu, v = vh + gv, by = background - ax;
    normal = .5 * weight * (u*u - v*v - bx*bx + ax*(ax - 2.*background));
    shear = weight * (u*v - bx*by);
    emf = weight * (u*by - v*bx);
    ''', 'legendre_mhd_weighted_fluxes',
)
lid_volume_work = cp.ElementwiseKernel(
    'float64 normal, float64 shear, float64 dn, float64 ds', 'float64 out',
    'out = normal*dn + shear*ds;', 'legendre_mhd_lid_volume_work',
)


class _PendingStage(NamedTuple):
    pressure: cp.ndarray
    metrics: cp.ndarray


class StageOps:
    def __init__(self, model: CudaLegendreMHD, state: _DeviceState) -> None:
        self.model = model
        self.context = model._device
        self.scalar = state.scalar
        self._time = state.t
        self._forces: list[cp.ndarray] = []

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return self.model.nonlinear_with_lifting(velocity)

    def force_term(self, weights: np.ndarray, dt: float) -> _Term:
        model = self.model
        if model._force_at is None:
            return float(dt*sum(weights)), model._force
        time = self._time + float(C[len(self._forces)])*dt
        self._forces.append(model._force_load(time))
        return dt, combine(*zip(weights, self._forces, strict=True))

    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> cp.ndarray:
        loads = cp.empty((2, 3*self.model.modes), dtype=cp.float64)
        weight, velocity = rhs[0]
        combine((weight, self.model.mass(velocity)), *rhs[1:], out=loads[0])
        combine(*convection, out=loads[1])
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        z, p, checks = self.model._responses(loads, 1., shift)
        return _DeviceResponses(_DeviceLoads(loads[0], loads[1], checks), z[0], z[1], p[0], p[1])

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: cp.ndarray | float) -> cp.ndarray:
        paired = dot(load, velocity)
        return paired if isinstance(lifting, float) and lifting == 0. else paired + lifting

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: cp.ndarray | float) -> _DeviceCorrection:
        load = solved.loads.convection
        scale = cp.sqrt(dot(load, load)*dot(solved.w, solved.w))
        return correct(predictor, dt, d, rhs, self.work(load, solved.v, lifting), dot(load, solved.w), scale)

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, _PendingStage]:
        fields = StageFields(velocity, loads.rhs, loads.convection, pressure, shift, dt, response)
        result = self.model._stage_checks.run_packed(self._check_fields, fields.pack())
        residual, cont, div, fields_ok = result[-4:]
        valid = correction.valid & (fields_ok != 0) & (scalar_residual <= _STAGE_TOLERANCE)
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=residual, divergence=div, continuity=cont, scalar_residual=scalar_residual,
            stage_ok=valid, solve_ok=cp.all(loads.checks[:, 2]),
            solve_residual=loads.checks[:, 0].max(), solve_constraint=loads.checks[:, 1].max(),
        )
        return result[:-4], _PendingStage(pressure, summary.pack())

    def _check_fields(self, packed: cp.ndarray) -> cp.ndarray:
        """Return the stiffness action and diagnostics of the full coupled stage."""
        model = self.model
        matmul = model._stage_checks.matmul
        velocity, rhs, convection, pressure, shift, dt, response = StageFields.unpack(packed, 3*model.modes)
        linear = model.apply_K(velocity, matmul=matmul)
        defect = combine((1., model.mass(velocity)), (shift, linear), (-1., rhs), (response, convection))
        defect[:model.cut] += dt*model._stokes.gradient(pressure)
        scale = 1+cp.abs(rhs).max()+cp.abs(response)*cp.abs(convection).max()
        residual = cp.abs(defect).max()/scale
        modal, physical = model._divergences(velocity, matmul=matmul)
        cont, div = modal.max(), physical.max()
        valid = (cp.isfinite(velocity).all() & cp.isfinite(pressure).all()
                 & (residual <= _STAGE_TOLERANCE)
                 & (cp.maximum(cont, div) <= model.tolerance*(1+cp.abs(velocity).max())))
        return cp.concatenate((linear, cp.stack((residual, cont, div, valid))))

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[_PendingStage]) -> Trial:
        rows = cp.stack([stage.metrics for stage in stages]).get()
        records = checked_stage_records(rows, (stage.pressure for stage in stages),
                                        backend='CUDA Legendre', equation='MHD')
        state = _DeviceState(t, records[-1].r, velocity, r, self.model._owner)
        return Trial(state, records, embedded)
