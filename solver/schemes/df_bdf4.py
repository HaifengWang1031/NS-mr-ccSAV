"""Fixed-step DF-BDF-4 for stationary-wall Legendre MHD.

Qin, Li & Yang, Adv. Comput. Math. 52, 104 (2026), Table 1 and
(3.2), (3.12)-(3.14). This multistep method takes explicit history,
independently of the one-step Scheme registry and its embedded estimators.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from ..spectral.assembly import Array
from ..spectral.mhd import LegendreMHD, LegendreMHDState
from ..spectral.mhd_picard import FrozenFields, relative_updates
from .sdirk3 import SDIRK3

GAMMA = 25. / 12.
HAT = (4., -3., 4./3., -.25)
EXTRAPOLATE = (4., -6., 4., -1.)


def _check(model: LegendreMHD, dt: float) -> None:
    if type(model) is not LegendreMHD:
        raise TypeError('DF-BDF-4 supports the stationary-wall CPU LegendreMHD model')
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError('Expected a finite positive constant step')


class _Node(NamedTuple):
    t: float
    z: Array


@dataclass(frozen=True)
class BDFHistory:
    """Four checked nodes, newest first. Use start or from_states to construct."""
    model: LegendreMHD
    dt: float
    _nodes: tuple[_Node, _Node, _Node, _Node]

    def __post_init__(self) -> None:
        _check(self.model, self.dt)
        if len(self._nodes) != 4:
            raise ValueError('Need four accepted nodes')
        for i, (t, z) in enumerate(self._nodes):
            if z.shape != (3*self.model.modes,) or not np.isfinite(t):
                raise ValueError('Incompatible state or nonfinite time')
            if i and not np.isclose(self._nodes[i-1].t - t, self.dt, rtol=1.e-10, atol=0.):
                raise ValueError('History must be uniformly spaced')

    @property
    def values(self) -> tuple[Array, ...]:
        return tuple(node.z for node in self._nodes)

    @property
    def t(self) -> float:
        return self._nodes[0].t

    def _advance(self, t: float, z: Array) -> BDFHistory:
        a, b, c, _ = self._nodes
        return BDFHistory(self.model, self.dt, (_Node(t, z), a, b, c))

    @classmethod
    def from_states(cls, model: LegendreMHD, states: Sequence[LegendreMHDState],
                    dt: float) -> BDFHistory:
        """Initialize from four chronological accepted nodes, including on restart."""
        _check(model, dt)
        if len(states) != 4:
            raise ValueError('Need four consecutive states in chronological order')
        a, b, c, d = (_Node(s.t, model.vector(s)) for s in states)
        return cls(model, dt, (d, c, b, a))

    @classmethod
    def start(cls, model: LegendreMHD, initial: LegendreMHDState, dt: float) -> BDFHistory:
        """Take three ordinary SDIRK3 steps. The paper does not prescribe a starter."""
        _check(model, dt)
        starter = SDIRK3()
        nodes = [initial]
        for _ in range(3):
            nodes.append(starter.step(model, nodes[-1], dt).state)
        return cls.from_states(model, nodes, dt)


@dataclass(frozen=True)
class PicardStep:
    history: BDFHistory
    iterations: int
    velocity_ratio_sq: float
    magnetic_ratio_sq: float
    max_linear_residual: float
    max_divergence: float


@dataclass(frozen=True)
class DFBDF4:
    """Simultaneous Picard updates. Only a converged step returns a new history."""
    epsilon: float = 1.e-10
    max_iterations: int = 50

    def __post_init__(self) -> None:
        if not np.isfinite(self.epsilon) or self.epsilon <= 0.:
            raise ValueError('Expected positive finite squared-ratio tolerance')
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('Expected a positive iteration limit')

    def step(self, model: LegendreMHD, history: BDFHistory) -> PicardStep:
        dt = history.dt
        _check(model, dt)
        t = history.t + dt
        if not np.isfinite(t) or t <= history.t:
            raise ValueError('Cannot advance the history time')
        if history.model is not model:
            raise ValueError('History belongs to a different model')
        hat = model.combine(*zip(HAT, history.values))
        previous = model.combine(*zip(EXTRAPOLATE, history.values))
        frozen = FrozenFields.evaluate(model, previous)
        known = model.mass(hat) + dt * model.stage_momentum().force(t)
        residual = divergence = 0.
        for i in range(1, self.max_iterations + 1):
            load = frozen.load(model, previous)
            # A single call solves the two independent shifted systems, including
            # full velocity/pressure residuals and both polynomial divergences.
            result = model.solve(known + dt*load, mass=GAMMA, viscosity=dt*model.nu)
            residual = max(residual, result.residual)
            divergence = max(divergence, result.divergence_inf)
            current = result.velocity
            du, db = relative_updates(model, current, previous)
            if max(du, db) < self.epsilon:
                updated = history._advance(t, current)
                return PicardStep(updated, i, du, db, residual, divergence)
            previous = current
        raise RuntimeError(f'Picard failed at t={t:.16g} after {i} iterations: '
                           f'ratios squared {(du, db)}, tolerance {self.epsilon}')
