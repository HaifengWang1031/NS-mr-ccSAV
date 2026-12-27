"""Fixed-count frozen-factor SAV stage solves, sharing the two Stokes responses."""
from dataclasses import dataclass
from math import isfinite
from typing import Any
import numpy as np

from ..core import Stage


@dataclass(frozen=True)
class ScalarCorrection:
    predictor: float
    values: tuple[float, ...]
    factor: float

    @property
    def r(self) -> float:
        return self.values[-1]

    @property
    def coupling(self) -> float:
        return _coupling(self.factor, self.r)

    def record(self, stage: Stage) -> Stage:
        stage.correction_predictor = self.predictor
        stage.corrections = list(self.values)
        stage.frozen_factor = self.factor
        return stage


def _correction_count(order: int) -> int:
    return max(1, order-1)


def _frozen_terms(z: Any, dt: float, d: float, beta: Any, order: int) -> tuple[Any, Any, Any]:
    """Arithmetic only: works on host numbers or resident scalar operands."""
    factor = 1. if order == 1 else (1+z if order == 2 else 1+z+z*z)
    if order == 4:
        factor = factor + z*z*z
    beta_term = dt*dt*factor*factor*beta
    return factor, beta_term, d+beta_term


def _frozen_quotient(rhs: Any, dt: float, factor: Any, alpha: Any,
                     beta_term: Any, denominator: Any) -> Any:
    return (rhs-dt*factor*alpha+beta_term)/denominator


def _coupling(factor: Any, r: Any) -> Any:
    return factor*(1-r)


def _negative_response_limit(scale: Any) -> Any:
    return -1e-12*(1+scale)


def solve_scalar_stage(predictor: float, dt: float, d: float, rhs: float,
                       alpha: float, beta: float, *, order: int) -> ScalarCorrection:
    """Apply the frozen update once for orders 1 and 2, twice for order 3, three times for order 4.

    The returned factor is evaluated at the penultimate iterate. Reuse it in
    velocity, pressure and scalar residuals, including any known lifting work.
    """
    if order not in (1, 2, 3, 4):
        raise ValueError('SAV order must be 1, 2, 3 or 4')
    if not np.isfinite([predictor, dt, d, rhs]).all() or dt <= 0 or d <= 0:
        raise ValueError('Invalid frozen SAV scalar inputs')
    # Response pairings can overflow during a trial. Let adaptivity retry it.
    if not isfinite(alpha) or not isfinite(beta):
        raise FloatingPointError('Nonfinite SAV response pairing')
    if beta < 0:
        raise ValueError('SAV response energy must be nonnegative')
    values = []
    z = predictor
    for _ in range(_correction_count(order)):
        factor, beta_term, denominator = _frozen_terms(z, dt, d, beta, order)
        if not np.isfinite(denominator) or denominator <= 0:
            raise RuntimeError('Invalid frozen SAV scalar denominator')
        z = _frozen_quotient(rhs, dt, factor, alpha, beta_term, denominator)
        if not np.isfinite(z):
            raise RuntimeError('Nonfinite frozen SAV correction')
        values.append(float(z))
    return ScalarCorrection(float(predictor), tuple(values), float(factor))
