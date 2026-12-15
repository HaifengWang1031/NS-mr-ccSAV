"""Independent pressure CG lanes with resident vectors and reductions."""
from __future__ import annotations

from collections.abc import Callable

import cupy as cp

_Operator = Callable[[cp.ndarray], cp.ndarray]
_POLL_EVERY_ITERATION_SIZE = 512**2
row_dot = cp.ReductionKernel('T x, T y', 'T out', 'x*y', 'a+b', 'out=a', '0', 'legendre_row_dot')
_UPDATE = cp.ElementwiseKernel(
    'T p, T r, T d, T q, T rho, T curvature, bool active', 'T next_p, T next_r', r'''
    next_p = p;
    next_r = r;
    if (active && rho > 0. && isfinite(rho) && curvature > 0. && isfinite(curvature)) {
        const T alpha = rho / curvature;
        next_p = p + alpha*d;
        next_r = r - alpha*q;
    }
    ''', 'legendre_cg_update',
)
_DIRECTION = cp.ElementwiseKernel(
    'T d, T z, T rho, T old_rho, bool active', 'T out',
    'out = active && rho > 0. && isfinite(rho) && old_rho > 0. && isfinite(old_rho) ? '
    'z + (rho/old_rho)*d : 0.;', 'legendre_cg_direction',
)


def pcg(rhs: cp.ndarray, schur: _Operator, precondition: _Operator,
        target: cp.ndarray, max_iterations: int) -> tuple[cp.ndarray, int]:
    """The caller certifies the result using the true, nonrecursive FP64 defect."""
    # At large sizes it costs more to launch an extra Schur action than to poll.
    poll_interval = 1 if rhs.shape[1] >= _POLL_EVERY_ITERATION_SIZE else 4
    norm = row_dot(rhs, rhs, axis=1, keepdims=True)
    active = (norm > target) & cp.isfinite(norm)
    pressure, residual = cp.zeros_like(rhs), rhs.copy()
    direction = precondition(residual)
    rho = row_dot(residual, direction, axis=1, keepdims=True)
    direction = cp.where(active, direction, 0.)
    for i in range(max_iterations):
        applied = schur(direction)
        curvature = row_dot(direction, applied, axis=1, keepdims=True)
        _UPDATE(pressure, residual, direction, applied, rho, curvature, active, pressure, residual)
        norm = row_dot(residual, residual, axis=1, keepdims=True)
        active &= (norm > target) & cp.isfinite(norm)
        if i+1 == max_iterations or (i % poll_interval == 0 and not bool(active.any())):
            return pressure, i+1
        z = precondition(residual)
        next_rho = row_dot(residual, z, axis=1, keepdims=True)
        _DIRECTION(direction, z, next_rho, rho, active, direction)
        rho = next_rho
    raise AssertionError('CG requires a positive iteration limit')
