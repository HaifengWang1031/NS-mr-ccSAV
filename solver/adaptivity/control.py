"""I/PI step factors, scalar acceptance criteria and natural-node history."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class IController:
    atol: float = 1e-8
    rtol: float = 1e-4
    safety: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 2.0
    min_step: float = 1e-10
    max_step: float = float('inf')
    max_rejections: int = 12
    max_steps: int = 1_000_000
    estimator_order: int = 3

    def __post_init__(self) -> None:
        if not np.isfinite([self.atol, self.rtol, self.safety, self.min_factor,
                            self.max_factor, self.min_step]).all():
            raise ValueError('Controller parameters must be finite')
        if self.atol < 0 or self.rtol < 0 or self.atol + self.rtol == 0:
            raise ValueError('At least one tolerance must be positive')
        if not (0 < self.safety < 1 and 0 < self.min_factor < 1 < self.max_factor):
            raise ValueError('Invalid I-controller factors')
        if self.min_step <= 0 or np.isnan(self.max_step) or self.max_step < self.min_step:
            raise ValueError('Invalid step bounds')
        if self.max_rejections < 0 or self.max_steps <= 0:
            raise ValueError('Invalid trial limits')
        if type(self.estimator_order) is not int or self.estimator_order < 1:
            raise ValueError('Invalid estimator order')

    def accepted_factor(self, error: float, previous_error: float | None) -> float:
        """Local I estimate, also used by PI until an accepted error is available."""
        if error == 0:
            return self.max_factor
        return float(np.clip(self.safety*error**(-1/self.estimator_order),
                             self.min_factor, self.max_factor))


@dataclass(frozen=True)
class PIController(IController):
    proportional: float = 0.7
    integral: float = 0.4
    error_floor: float = 1e-14

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite([self.proportional, self.integral, self.error_floor]).all() \
                or self.proportional <= self.integral or self.integral < 0 \
                or not 0 < self.error_floor < 1:
            raise ValueError('Invalid PI-controller parameters')

    def accepted_factor(self, error: float, previous_error: float | None) -> float:
        if previous_error is None:
            return super().accepted_factor(error, previous_error)
        current = max(error, self.error_floor)
        previous = max(previous_error, self.error_floor)
        factor = self.safety * current**(-self.proportional/self.estimator_order) \
                 * previous**(self.integral/self.estimator_order)
        return float(np.clip(factor, self.min_factor, self.max_factor))


@dataclass(frozen=True)
class ScalarErrorControl:
    """Local defect against r'=-gamma*r, scaled by a fixed absolute tolerance.

    This controls the first-order auxiliary update, whose local defect is O(h^2).
    It does not impose an absolute bound on the accumulated scalar error |r|.
    ``estimator_order`` is the power used by the step-control law; the default
    remains 2 for compatibility with existing trajectories.
    """
    atol: float
    gamma: float
    estimator_order: int = 2

    def __post_init__(self) -> None:
        if not np.isfinite([self.atol, self.gamma]).all() or self.atol <= 0 \
                or self.gamma < 0:
            raise ValueError('Invalid scalar error controls')
        if type(self.estimator_order) is not int or self.estimator_order < 1:
            raise ValueError('Invalid scalar estimator order')

    def defect(self, old_r: float, trial_r: float, step: float) -> float:
        return float(trial_r-np.exp(-self.gamma*step)*old_r)


@dataclass(frozen=True)
class ScalarAmplitudeControl:
    """Bound the absolute trial endpoint scalar, not its local defect.

    ``estimator_order`` configures the power in the step-control law. The
    default 2 preserves existing amplitude-controlled trajectories; a caller
    may explicitly select another positive integer, such as 1 for E_r**(-1).
    This setting describes the control law rather than an asymptotic order
    of the endpoint-amplitude indicator.
    """
    atol: float
    estimator_order: int = 2

    def __post_init__(self) -> None:
        if not isfinite(self.atol) or self.atol <= 0:
            raise ValueError('Scalar amplitude tolerance must be finite and positive')
        if type(self.estimator_order) is not int or self.estimator_order < 1:
            raise ValueError('Invalid scalar estimator order')


@dataclass(frozen=True)
class AdaptiveContinuation:
    """Natural-node restart data; no accepted PI component is reset on restart."""
    step: float
    previous_error: float | None = None
    previous_u: float | None = None
    previous_r: float | None = None
    accepted_steps: int = 0
    attempted_steps: int = 0
