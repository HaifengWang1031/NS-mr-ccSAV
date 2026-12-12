"""Resident FP64 array and SAV scalar primitives shared by CUDA models."""
from __future__ import annotations

from functools import cache
from typing import NamedTuple

import cupy as cp
import numpy as np
from cupy.cuda import cublas

from solver.core import Stage
from solver.schemes.scalar_correction import (
    _correction_count,
    _coupling,
    _frozen_quotient,
    _frozen_terms,
    _negative_response_limit,
)
from solver.schemes.sdirk3_mrsav import _DeviceCorrection, _Term


class StageSummary[T](NamedTuple):
    """Same field order for packing device scalars and reading host floats."""
    predictor: T
    first: T
    r: T
    factor: T
    residual: T
    divergence: T
    scalar_residual: T
    stage_ok: T
    solve_ok: T
    solve_residual: T
    solve_constraint: T
    continuity: T | None = None

    def pack(self) -> cp.ndarray:
        # MAC continuity equals physical divergence. Transfer it only once.
        return cp.stack(self[:-1] if self.continuity is None else tuple(self))


def stage_record(s: StageSummary[float], pressure: cp.ndarray) -> Stage:
    continuity = s.divergence if s.continuity is None else s.continuity
    return Stage(pressure, s.residual, s.divergence, s.r,
                 scalar_residual=s.scalar_residual, continuity_residual=continuity,
                 correction_predictor=s.predictor, corrections=[s.first, s.r],
                 frozen_factor=s.factor)


def dot(left: cp.ndarray, right: cp.ndarray) -> cp.ndarray:
    """FP64 vector product with a device scalar and no full product field."""
    if (left.ndim != 1 or left.shape != right.shape or left.dtype != cp.float64
            or right.dtype != cp.float64 or left.device.id != right.device.id
            or not left.flags.c_contiguous or not right.flags.c_contiguous):
        raise ValueError('dot requires matching contiguous CUDA FP64 vectors on one device')
    handle = left.device.cublas_handle
    mode = cublas.getPointerMode(handle)
    out = cp.empty((), dtype=cp.float64)
    # CuPy binds ddot to the current stream even when the handle last ran on
    # a stream that has since been destroyed.
    try:
        cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_DEVICE)
        cublas.ddot(handle, left.size, left.data.ptr, 1, right.data.ptr, 1, out.data.ptr)
    finally:
        cublas.setPointerMode(handle, mode)
    return out


@cache
def _combiner(count: int) -> cp.ElementwiseKernel:
    inputs = ', '.join(f'float64 w{i}, float64 x{i}' for i in range(count))
    additions = ' '.join(f'sum += w{i}*x{i};' for i in range(count))
    # The destination may alias one input; read all terms before the store.
    return cp.ElementwiseKernel(inputs, 'float64 y', f'double sum = 0.; {additions} y = sum;',
                                f'cuda_stage_combine_{count}', options=('--fmad=false',))


def combine(*terms: _Term, out: cp.ndarray | None = None) -> cp.ndarray:
    args = tuple(value for term in terms for value in term)
    kernel = _combiner(len(terms))
    return kernel(*args) if out is None else kernel(*args, out)


def correct(predictor: cp.ndarray, dt: float, d: float, rhs: cp.ndarray,
            alpha: cp.ndarray, beta: cp.ndarray, scale: cp.ndarray) -> _DeviceCorrection:
    valid = (np.isfinite(d) and d > 0) & cp.isfinite(predictor) & cp.isfinite(rhs)
    valid = valid & cp.isfinite(alpha) & cp.isfinite(beta) & (
        (beta >= 0.) | (beta >= _negative_response_limit(scale))
    )
    beta = cp.maximum(beta, 0.)
    z = predictor
    values = []
    for _ in range(_correction_count(3)):
        factor, beta_term, denominator = _frozen_terms(z, dt, d, beta, 3)
        z = _frozen_quotient(rhs, dt, factor, alpha, beta_term, denominator)
        valid = valid & cp.isfinite(denominator) & (denominator > 0.) & cp.isfinite(z)
        values.append(z)
    coupling = _coupling(factor, z)
    return _DeviceCorrection(values[0], z, factor, coupling, valid & cp.isfinite(coupling))
