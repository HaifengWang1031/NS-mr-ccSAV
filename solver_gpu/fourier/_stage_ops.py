"""Fourier adapter to the shared resident SDIRK3-mr-SAV stages."""
from __future__ import annotations

from functools import cache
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

from .._stage_arrays import correct
from ._nonlinear import _tiled_mhd
from ._reductions import mhd_divergence, projected_stage_metrics, response_metrics, sav_pairings
from ._stage_band import merge

if TYPE_CHECKING:
    from .model import _Periodic, _Resident


_MHD_STAGE_POINTS = 1 << 24


def _large_mhd(model: _Periodic) -> bool:
    return model._projected and model.space.nx*model.space.ny >= _MHD_STAGE_POINTS


@cache
def _combiner(n: int) -> cp.ElementwiseKernel:
    args = ', '.join(f'float64 a{i}, complex128 z{i}' for i in range(n))
    additions = ' '.join(f'total += a{i}*z{i};' for i in range(n))
    # CuPy's trivially constructed complex type does not initialize its storage.
    return cp.ElementwiseKernel(args, 'complex128 out',
                                f'complex<double> total(0., 0.); {additions} out = total;',
                                f'fourier_combine_{n}', options=('--fmad=false',))


def combine(*terms: _Term, out: cp.ndarray | None = None) -> cp.ndarray:
    args = tuple(x for pair in terms for x in pair)
    kernel = _combiner(len(terms))
    return kernel(*args) if out is None else kernel(*args, out)


def response_checks(model: _Periodic, z: cp.ndarray, p: cp.ndarray, rhs: cp.ndarray,
                    mass: float, viscosity: float, *,
                    certify_scale: bool = False) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Per-RHS full shifted equation and complete physical divergence checks."""
    ops = model._ops
    defect, load_max, vmax = response_metrics(
        z, p, rhs, model._damping, ops.kx, ops.ky, mass, viscosity, projected=model._projected,
    )
    residual = defect/(1+load_max)
    if z.shape[0] > 1 and _large_mhd(model):
        # Use the same two-field plan as the combined stage; do not retain a four-field workspace.
        physical = cp.stack([cp.max(ops.physical_max(ops.divergence(column), overwrite=True)) for column in z])
    else:
        div = ops.physical_max(ops.divergence(z), overwrite=True)
        physical = cp.max(div, axis=1) if model._projected else div
    if not model._projected:
        # Below the unscaled tolerance, the scaled inequality holds for any
        # finite physical velocity. Bound the unnormalized FFT intermediates
        # away from overflow; retain the exact physical scale at the boundary.
        safe_mode = np.finfo(np.float64).max/(4*model.space.nx*model.space.ny)
        if not certify_scale or not bool(cp.all((physical <= model.tolerance) & (vmax < safe_mode))):
            vmax = cp.max(ops.physical_max(z), axis=1)
    valid = (cp.isfinite(residual) & cp.isfinite(physical) & cp.isfinite(vmax)
             & (residual <= model.tolerance) & (physical <= model.tolerance*(1+vmax)))
    return residual, physical, valid


class _Pending(NamedTuple):
    pressure: cp.ndarray
    metrics: cp.ndarray
    div: cp.ndarray


class StageOps:
    def __init__(self, model: _Periodic, state: _Resident) -> None:
        self._model = model
        self.context, self.scalar = model._device, state.scalar
        self._t = state.t
        self._forces: list[cp.ndarray] = []
        self._zero_force = model._constant is None and model._force_at is None
        ny, nx = model.space.shape
        self._band = (2*((ny-1)//3)+1, (nx-1)//3+1) if _large_mhd(model) else None

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, float]:
        if self._band is not None:
            return _tiled_mhd(self._model._ops, velocity, compact=True), 0.
        return self._model._nonlinear(velocity), 0.

    def force_term(self, weights: np.ndarray, dt: float) -> _Term:
        model = self._model
        if model._force_at is None:
            return (0., None) if self._zero_force else (float(dt*sum(weights)), model._constant)
        load = model._force(self._t+float(C[len(self._forces)])*dt, retain=len(weights) < len(DHAT))
        assert load is not None
        self._forces.append(load)
        return dt, combine(*zip(weights, self._forces, strict=True))

    def pack_loads(self, rhs: tuple[_Term, ...], convection: list[_Term]) -> cp.ndarray:
        loads = cp.empty((2, *self._model._shape), dtype=cp.complex128)
        if self._band is None:
            combine(*((rhs[0], *rhs[2:]) if self._zero_force else rhs), out=loads[0])
            combine(*convection, out=loads[1])
        else:
            full = rhs[:1] if self._zero_force else rhs[:2]
            if len(rhs) > 2:
                merge(loads[0], full, rhs[2:])
            else:
                combine(*full, out=loads[0])
            merge(loads[1], (), convection)
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        m = self._model
        z, p = m._ops.response(loads, m._damping, mass=1., viscosity=shift, projected=m._projected)
        checks = response_checks(m, z, p, loads, 1., shift, certify_scale=True)
        return _DeviceResponses(_DeviceLoads(loads[0], loads[1], checks), z[0], z[1], p[0], p[1])

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float) -> cp.ndarray:
        return self._model._ops.inner(load, velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: float) -> _DeviceCorrection:
        space = self._model.space
        alpha, beta, load_squared, response_squared = sav_pairings(
            solved.loads.convection, solved.v, solved.w, space.nx, space.area,
        )
        return correct(predictor, dt, d, rhs, alpha, beta, cp.sqrt(load_squared*response_squared))

    def check(self, velocity: cp.ndarray, pressure: cp.ndarray, loads: _DeviceLoads,
              predictor: cp.ndarray, correction: _DeviceCorrection, scalar_residual: cp.ndarray, *,
              shift: float, dt: float, response: cp.ndarray) -> tuple[cp.ndarray, _Pending]:
        m = self._model
        ops = m._ops
        if self._band is not None:
            divergence, cont = mhd_divergence(velocity, ops.kx, ops.ky)
        else:
            divergence = ops.divergence(velocity)
            cont = cp.max(cp.abs(divergence))
        physical = cp.atleast_1d(ops.physical_max(divergence, overwrite=True))
        del divergence
        div = cp.max(physical)
        con = loads.convection
        if m._projected:
            linear, mom, vmax = projected_stage_metrics(
                velocity, loads.rhs, con, m._damping, shift, response, band=self._band,
            )
        else:
            linear = m._damping*velocity
            defect = combine((1., velocity), (shift, linear), (dt, ops.gradient(pressure)),
                             (-1., loads.rhs), (response, con))
            mom = cp.max(cp.abs(defect))/(1+cp.max(cp.abs(loads.rhs))+cp.abs(response)*cp.max(cp.abs(con)))
            vmax = cp.max(cp.abs(velocity))
        ok = (correction.valid & cp.isfinite(mom) & cp.isfinite(div) & cp.isfinite(cont)
              & cp.isfinite(scalar_residual) & (mom <= _STAGE_TOLERANCE)
              & (scalar_residual <= _STAGE_TOLERANCE) & (cont <= _STAGE_TOLERANCE*(1+vmax)))
        if m._projected:
            ok &= div <= m.tolerance*(1+vmax)
        res, resp_div, resp_ok = loads.checks
        metrics = cp.stack((predictor, correction.first, correction.r, correction.factor, mom, div, cont,
                            scalar_residual, ok, cp.all(resp_ok), cp.max(res), cp.max(resp_div)))
        return linear, _Pending(pressure, metrics, physical)

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[_Pending]) -> Trial:
        # A single scalar transfer covers the stages, without materializing pressure.
        summary = cp.stack([cp.concatenate((s.metrics,s.div)) for s in stages]).get()
        records = []
        for stage, row in zip(stages, summary, strict=True):
            predictor, first, aux, factor, mom, div, cont, scalar, ok, solved, res, resp_div = map(float, row[:12])
            if not solved:
                raise RuntimeError(f'CUDA Fourier momentum/divergence check failed: {res:.3e}, {resp_div:.3e}')
            if not ok:
                raise RuntimeError(f'CUDA Fourier SAV stage residuals {mom:.3e}, {scalar:.3e}, continuity {cont:.3e}')
            records.append(Stage(stage.pressure, mom, div, aux, scalar_residual=scalar, continuity_residual=cont,
                                 correction_predictor=predictor, corrections=[first,aux], frozen_factor=factor))
        state = self._model._resident(t, velocity, records[-1].r, r, tuple(map(float, summary[-1,12:])))
        return Trial(state, records, embedded)
