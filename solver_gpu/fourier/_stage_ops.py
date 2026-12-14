"""Fourier adapter to the shared resident SDIRK3-mr-SAV stages."""
from __future__ import annotations

from functools import cache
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

from .._stage_arrays import correct
from .._stage_summary import StageSummary, checked_stage_records
from ._nonlinear import _tiled_mhd
from ._reductions import (mhd_divergence, ns_stage_metrics, mhd_stage_metrics,
                          response_metrics, sav_pairings)
from ._stage_band import merge

if TYPE_CHECKING:
    from .model import _Periodic, _Resident


_MHD_STAGE_POINTS = 1 << 24


def _large_mhd(model: _Periodic) -> bool:
    return model._is_mhd and model.space.nx*model.space.ny >= _MHD_STAGE_POINTS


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
        z, p, rhs, model._damping, ops.kx, ops.ky, mass, viscosity, is_mhd=model._is_mhd,
    )
    residual = defect/(1+load_max)
    if z.shape[0] > 1 and _large_mhd(model):
        # Use the same two-field plan as the combined stage; do not retain a four-field workspace.
        physical = cp.stack([cp.max(ops.physical_max(ops.coordinate_divergence(column), overwrite=True)) for column in z])
    else:
        div = ops.physical_max(ops.coordinate_divergence(z), overwrite=True)
        physical = cp.max(div, axis=1) if model._is_mhd else div
    if not model._is_mhd:
        # Below the unscaled tolerance, the scaled inequality holds for any
        # finite physical velocity. Bound the unnormalized FFT intermediates
        # away from overflow; retain the exact physical scale at the boundary.
        safe_mode = np.finfo(np.float64).max/(4*model.space.nx*model.space.ny)
        if not certify_scale or not bool(cp.all((physical <= model.tolerance) & (vmax < safe_mode))):
            vmax = cp.max(ops.physical_max(ops.expand(z), overwrite=True), axis=1)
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
        m = self._model
        previous, force, *diffusion = rhs
        if not m._is_mhd:
            # Only the mass and diffusion terms are transverse. The pressure
            # needs the entire force and convection, including their gradients.
            loads = cp.empty((2, *m._cartesian), dtype=cp.complex128)
            z = combine(previous, *diffusion) if diffusion else previous[1]
            m._ops.expand(z, out=loads[0])
            if not self._zero_force:
                combine((1., loads[0]), force, out=loads[0])
            combine(*convection, out=loads[1])
            return loads
        loads = cp.empty((2, *m._shape), dtype=cp.complex128)
        full = (previous,) if self._zero_force else (previous, force)
        if self._band is None:
            combine(*full, *diffusion, out=loads[0])
            combine(*convection, out=loads[1])
        else:
            if diffusion:
                merge(loads[0], full, diffusion)
            else:
                combine(*full, out=loads[0])
            merge(loads[1], (), convection)
        return loads

    def solve_stage(self, loads: cp.ndarray, *, shift: float) -> _DeviceResponses:
        m = self._model
        z, p = m._ops.response(loads, m._damping, mass=1., viscosity=shift, is_mhd=m._is_mhd)
        checks = response_checks(m, z, p, loads, 1., shift, certify_scale=True)
        return _DeviceResponses(_DeviceLoads(loads[0], loads[1], checks), z[0], z[1], p[0], p[1])

    def combine_into(self, out: cp.ndarray, *terms: _Term) -> None:
        combine(*terms, out=out)

    def work(self, load: cp.ndarray, velocity: cp.ndarray, lifting: float) -> cp.ndarray:
        ops = self._model._ops
        return ops.inner(load if self._model._is_mhd else ops.encode(load), velocity)

    def correct(self, predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
                solved: _DeviceResponses, lifting: float) -> _DeviceCorrection:
        space = self._model.space
        ops = self._model._ops
        alpha, beta, load_squared, response_squared = sav_pairings(
            solved.loads.convection, solved.v, solved.w, space.nx, space.area,
            ns_waves=None if self._model._is_mhd else (ops.kx, ops.ky),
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
            divergence = ops.coordinate_divergence(velocity)
            cont = cp.max(cp.abs(divergence))
        physical = cp.atleast_1d(ops.physical_max(divergence, overwrite=True))
        del divergence
        div = cp.max(physical)
        con = loads.convection
        if m._is_mhd:
            linear, mom, vmax = mhd_stage_metrics(
                velocity, loads.rhs, con, m._damping, shift, response, band=self._band,
            )
        else:
            linear, mom, vmax = ns_stage_metrics(
                velocity, pressure, loads.rhs, con, m._damping, ops.kx, ops.ky, shift, dt, response,
            )
        ok = (correction.valid & cp.isfinite(mom) & cp.isfinite(div) & cp.isfinite(cont)
              & cp.isfinite(scalar_residual) & (mom <= _STAGE_TOLERANCE)
              & (scalar_residual <= _STAGE_TOLERANCE) & (cont <= _STAGE_TOLERANCE*(1+vmax)))
        if m._is_mhd:
            ok &= div <= m.tolerance*(1+vmax)
        res, resp_div, resp_ok = loads.checks
        summary = StageSummary(
            predictor=predictor, first=correction.first, r=correction.r, factor=correction.factor,
            residual=mom, divergence=div, continuity=cont, scalar_residual=scalar_residual,
            stage_ok=ok, solve_ok=cp.all(resp_ok), solve_residual=cp.max(res), solve_constraint=cp.max(resp_div),
        )
        return linear, _Pending(pressure, summary.pack(), physical)

    def finish(self, t: float, velocity: cp.ndarray, r: cp.ndarray, embedded: cp.ndarray,
               linear: cp.ndarray, stages: list[_Pending]) -> Trial:
        # A single scalar transfer covers the stages, without materializing pressure.
        width = stages[-1].metrics.size
        rows = cp.stack([cp.concatenate((stage.metrics, stage.div)) for stage in stages]).get()
        records = checked_stage_records(rows[:, :width], (stage.pressure for stage in stages),
                                        backend='CUDA Fourier', equation='momentum', constraint='divergence')
        divergences = tuple(map(float, rows[-1, width:]))
        state = self._model._resident(t, velocity, records[-1].r, r, divergences)
        return Trial(state, records, embedded)
