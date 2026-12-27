"""CPU incremental SDIRK loop. The optional lower solution is a combination of stage states."""
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

from ..core import Trial
from ..model import Model, stage_divergences
from ..momentum import stage_momentum
from ._sav_stage import StageEquation, solve_sav_stage
from .sdirk_coefficients import Table


@dataclass(slots=True)
class TableSDIRK:
    name: str
    coeff: Table
    gamma: float | None = None

    def __post_init__(self) -> None:
        if self.name.endswith('_mrsav') and self.gamma is None:
            raise ValueError('A SAV pair requires a finite nonnegative gamma')
        if self.gamma is not None and (not isfinite(self.gamma) or self.gamma < 0):
            raise ValueError('gamma must be finite and nonnegative')

    def step(self, model: Model, state: Any, dt: float) -> Trial:
        return self.step_from_vector(model, state, dt)

    def step_from_vector(self, model: Model, state: Any, dt: float, old: Any = None) -> Trial:
        """The adaptive driver may supply its packed copy of the same accepted state."""
        if getattr(model, '_sdirk3_mrsav_device', None) is not None:
            raise TypeError(f'{self.name} is CPU only. The resident path requires sdirk3_mrsav.')
        if not isfinite(state.t) or (self.gamma is not None and not isfinite(state.r)):
            raise ValueError('Invalid time or scalar state')
        t = self.coeff
        return advance(model, state, dt, self.gamma, order=t.order, nodes=t.c, d=t.D, dhat=t.Dhat,
                       weights=t.embedded, old=old)


def advance(model: Model, state: Any, dt: float, gamma: float | None, *, order: int,
            nodes: np.ndarray, d: np.ndarray, dhat: np.ndarray, weights: np.ndarray | None = None,
            old: Any = None) -> Trial:
    """Use one shift per step, including both SAV responses. Supply no weights for legacy SDIRK74."""
    if not isfinite(dt) or dt <= 0:
        raise ValueError('Invalid step size')
    momentum = stage_momentum(model)
    velocity = model.vector(state) if old is None else old
    linear: list[Any] = []
    nonlinear: list[tuple[Any, float]] = []
    forces: list[Any] = []
    scalars = [state.r if gamma is not None else 0.]
    stages = []
    diagonal = d[0, 0]
    shift = model.nu*dt*diagonal
    lower = None
    # The node at zero is the input, not an implicit solve. The last stage is the output.
    for i, node in enumerate(nodes[:-1]):
        if weights is not None:
            term = (float(weights[i]), velocity)
            lower = model.combine(term) if lower is None else model.combine((1., lower), term)
        nonlinear.append(momentum.nonlinear_with_lifting(velocity))
        sample = momentum.force(state.t + node*dt)
        # A time-dependent callback can overwrite its last result. Keep immutable model-owned
        # loads by identity so the constant Fourier forcing path can still factor out the sum.
        if i+1 < len(d) and isinstance(sample, np.ndarray) and sample.flags.writeable:
            sample = sample.copy()
        forces.append(sample)
        explicit = dhat[i, :i+1]
        convection = model.combine(*[(w, load) for w, (load, _) in zip(explicit, nonlinear, strict=True)])
        force = momentum.force_term(explicit, forces, dt)
        diffusion = [(-model.nu*dt*d[i, j], load) for j, load in enumerate(linear)]
        mass = (1., momentum.mass(velocity))
        keep = i+1 < len(d)
        if gamma is None:
            rhs = model.combine(mass, force, (-dt, convection), *diffusion)
            solved = momentum.solve(rhs, mass=1., viscosity=shift)
            velocity = solved.velocity
            physical, continuity = stage_divergences(model, velocity)
            stage = model.stage(model.combine((1/dt, solved.pressure)), solved.residual,
                                physical, continuity_residual=continuity)
            if keep:
                linear.append(momentum.linear(velocity))
        else:
            lifting = float(sum(w*work for w, (_, work) in zip(explicit, nonlinear, strict=True)))
            equation = StageEquation(
                dt=dt, shift=shift, predictor=scalars[-1], scalar_mass=1+gamma*dt*diagonal,
                scalar_rhs=scalars[-1]-gamma*dt*sum(d[i, j]*scalars[j+1] for j in range(i)),
            )
            rhs = model.combine(mass, force, *diffusion)
            velocity, stage, load = solve_sav_stage(
                momentum, equation, rhs, convection, lifting, order=order, keep_linear=keep,
            )
            scalars.append(stage.r)
            if keep:
                linear.append(load)
        stages.append(stage)
    return Trial(model.state(state.t+dt, velocity, scalars[-1]), stages, lower)
