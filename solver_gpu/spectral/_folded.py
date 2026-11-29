"""Reflect Gauss half-grids using the exact parity of the Legendre basis."""
from __future__ import annotations

import cupy as cp

from solver.spectral.assembly import Array

_UNFOLD = cp.ElementwiseKernel(
    'raw float64 even, raw float64 odd, int32 count, int32 positive, int32 sign', 'float64 out', r'''
    const int j = i % count, half = count/2;
    const auto row = (i/count)*positive;
    if (j >= half) { const auto k = row+j-half; out = even[k]+odd[k]; }
    else { const auto k = row+count-1-j-half; out = sign*(even[k]-odd[k]); }
    ''', 'legendre_gauss_unfold',
)
_FOLD = cp.ElementwiseKernel(
    'raw float64 field, int32 count, int32 positive', 'float64 even, float64 odd', r'''
    const int j = i % positive + count/2, mirror = count-1-j;
    const auto row = (i/positive)*count;
    const double right = field[row+j];
    const bool pair = mirror < j;
    const double left = pair ? field[row+mirror] : 0.;
    even = right+left;
    odd = pair ? right-left : 0.;  // The Gauss center belongs only to the even fold.
    ''', 'legendre_gauss_fold',
)
_REFLECTED_MAX = cp.ReductionKernel(
    'float64 even, float64 odd', 'float64 out', 'abs(even)+abs(odd)', 'max(a,b)',
    'out=a', '0', 'legendre_gauss_reflected_max',
)


class Values:
    def __init__(self, values: Array) -> None:
        self._n, self._nodes = values.shape
        self._positive = self._nodes-self._nodes//2
        self._values = self._split(values)

    def _split(self, matrix: Array) -> tuple[cp.ndarray, cp.ndarray]:
        half = self._nodes//2
        return cp.asarray(matrix[::2, half:], order='C'), cp.asarray(matrix[1::2, half:], order='C')

    def _coefficients(self, c: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        c = c.reshape(-1, self._n)
        return cp.ascontiguousarray(c[:, ::2]), cp.ascontiguousarray(c[:, 1::2])

    def _evaluate(self, shape: tuple[int, ...], c: tuple[cp.ndarray, cp.ndarray],
                  factors: tuple[cp.ndarray, cp.ndarray], sign: int) -> cp.ndarray:
        e, o = c[0] @ factors[0], c[1] @ factors[1]
        return _UNFOLD(e, o, self._nodes, self._positive, sign,
                       size=len(e)*self._nodes).reshape((*shape, self._nodes))

    def value(self, c: cp.ndarray) -> cp.ndarray:
        return self._evaluate(c.shape[:-1], self._coefficients(c), self._values, 1)

    def max_abs(self, c: cp.ndarray) -> cp.ndarray:
        """Reduce both reflection signs without allocating a full sample grid."""
        even, odd = self._coefficients(c)
        ve, vo = self._values
        # max(|e+o|, |e-o|) = |e|+|o|. At an unpaired Gauss center o=0.
        return _REFLECTED_MAX(even @ ve, odd @ vo)


class Axis(Values):
    def __init__(self, values: Array, derivatives: Array, riesz: Array) -> None:
        super().__init__(values)
        self._derivatives = self._split(derivatives)
        self._riesz = self._split(riesz)

    def sample(self, c: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        coefficients = self._coefficients(c)
        shape = c.shape[:-1]
        return (self._evaluate(shape, coefficients, self._values, 1),
                self._evaluate(shape, coefficients, self._derivatives, -1))

    def project(self, values: cp.ndarray) -> cp.ndarray:
        data = cp.ascontiguousarray(values.reshape(-1, self._nodes))
        e, o = _FOLD(data, self._nodes, self._positive, size=len(data)*self._positive)
        coefficients = cp.empty((len(data), self._n), dtype=cp.float64)
        coefficients[:, ::2] = e.reshape(len(data), self._positive) @ self._riesz[0].T
        coefficients[:, 1::2] = o.reshape(len(data), self._positive) @ self._riesz[1].T
        return coefficients.reshape((*values.shape[:-1], self._n))
