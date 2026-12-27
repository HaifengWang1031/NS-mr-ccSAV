"""Seven-stage IMEX-SDIRK(7,4) increments, with optional frozen mr-ccSAV."""
from math import isfinite
from typing import Any

from ..core import Trial
from ..model import Model
from ._sdirk_step import advance
from .sdirk74_coefficients import C, D, DHAT


class SDIRK74:
    name = 'sdirk74'

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        return advance(model, state, dt, None, order=4, nodes=C, d=D, dhat=DHAT)


class SDIRK74MRSAV:
    name = 'sdirk74_mrsav'

    def __init__(self, gamma: float = 1.) -> None:
        if not isfinite(gamma) or gamma < 0:
            raise ValueError('gamma must be finite and nonnegative')
        self.gamma = gamma

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        return advance(model, state, dt, self.gamma, order=4, nodes=C, d=D, dhat=DHAT)
