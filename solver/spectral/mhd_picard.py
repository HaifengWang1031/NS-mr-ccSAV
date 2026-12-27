"""Mixed MHD right-hand sides for stationary walls, in Alfvén units."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._mhd_fields import induction_load, reconstruct
from .assembly import Array
from .mhd import LegendreMHD


@dataclass(frozen=True)
class FrozenFields:
    """Extrapolated velocity and total magnetic field on the model's Gauss grid."""
    u: Array
    v: Array
    bx: Array
    by: Array
    _extrapolated: Array

    @classmethod
    def evaluate(cls, model: LegendreMHD, z: Array) -> FrozenFields:
        u, v, bx, by = reconstruct(z, model.X, model.Y, curls=False)
        return cls(u, v, bx + model.background_bx, by + model.background_by, z)

    def load(self, model: LegendreMHD, iterate: Array) -> Array:
        """Equations (3.12)-(3.13), both evaluated at the same previous iterate.

        The extrapolated advector is solenoidal. Integrate its transport by
        parts against no-slip tests. The Lorentz current uses the iterated
        potential, whereas both magnetic factors multiplying u and j are frozen.
        """
        x, y, w = model.X, model.Y, model.weight
        cu, cv, a = iterate.reshape(3, model.n, model.n)
        initial = iterate is self._extrapolated
        u = self.u if initial else x.val @ cu @ y.val.T
        v = self.v if initial else x.val @ cv @ y.val.T
        j = -(x.second @ a @ y.val.T + x.val @ a @ y.second.T)

        def momentum(component: Array, lorentz: Array) -> Array:
            weighted = w * component
            return (x.grad.T @ (weighted * self.u) @ y.val
                    + x.val.T @ (weighted * self.v) @ y.grad
                    + x.val.T @ (w * lorentz) @ y.val)

        # curl of the magnetic test (c_y, -c_x) is -Delta c.
        emf = w * (u * self.by - v * self.bx)
        return np.stack((momentum(u, -j * self.by), momentum(v, j * self.bx),
                         -induction_load(x, y, emf))).ravel()


def relative_updates(model: LegendreMHD, new: Array, old: Array) -> tuple[float, float]:
    """Squared L2 ratios in (3.14), using total B in the denominator."""
    cut = 2 * model.modes
    delta = new - old
    dmass, mass = model.mass(delta), model.mass(new)
    # A constant is L2 orthogonal to the curl of a zero-trace potential.
    background = model.space.lx * model.space.ly * (model.background_bx**2 + model.background_by**2)

    def ratio(part: slice, lift: float = 0.) -> float:
        num = float(delta[part] @ dmass[part])
        den = float(new[part] @ mass[part]) + lift
        if not np.isfinite([num, den]).all() or min(num, den) < 0:
            raise FloatingPointError('Invalid squared field norm')
        if den == 0.:
            return 0. if num == 0. else float('inf')
        return num / den

    return ratio(slice(cut)), ratio(slice(cut, None), background)
