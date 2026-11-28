"""Fixed-count frozen-factor SAV stage solves, sharing the two Stokes responses."""
from dataclasses import dataclass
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
    return 2 if order == 3 else 1


def _frozen_terms(z: Any, dt: float, d: float, beta: Any, order: int) -> tuple[Any, Any, Any]:
    """Arithmetic only: works on host numbers or resident scalar operands."""
    factor = 1. if order == 1 else (1+z if order == 2 else 1+z+z*z)
    response = dt*dt*factor*factor*beta
    return factor, response, d+response


def _frozen_quotient(rhs: Any, dt: float, factor: Any, alpha: Any,
                     response: Any, denominator: Any) -> Any:
    return (rhs-dt*factor*alpha+response)/denominator


def _coupling(factor: Any, r: Any) -> Any:
    return factor*(1-r)


def _negative_response_limit(scale: Any) -> Any:
    return -1e-12*(1+scale)


def solve_scalar_stage(predictor: float, dt: float, d: float, rhs: float,
                       alpha: float, beta: float, *, order: int) -> ScalarCorrection:
    """Apply Phi exactly once for orders1/2 and exactly twice for order3.

    The returned factor is evaluated at the penultimate iterate. Reuse it in
    velocity, pressure and scalar residuals, including any known lifting work.
    """
    if order not in (1, 2, 3):
        raise ValueError('SAV order must be 1, 2 or 3')
    if not np.isfinite([predictor, dt, d, rhs, alpha, beta]).all() or dt <= 0 or d <= 0 or beta < 0:
        raise ValueError('Invalid frozen SAV scalar inputs')
    values = []
    z = predictor
    for _ in range(_correction_count(order)):
        factor, response, denominator = _frozen_terms(z, dt, d, beta, order)
        if not np.isfinite(denominator) or denominator <= 0:
            raise RuntimeError('Invalid frozen SAV scalar denominator')
        z = _frozen_quotient(rhs, dt, factor, alpha, response, denominator)
        if not np.isfinite(z):
            raise RuntimeError('Nonfinite frozen SAV correction')
        values.append(float(z))
    return ScalarCorrection(float(predictor), tuple(values), float(factor))
