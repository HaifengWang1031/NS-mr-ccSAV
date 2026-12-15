"""Real Fourier synthesis and energy-adjoint Galerkin loads on a common grid."""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander

from ._compact_modes import CompactModes
from .modes import Diagonal, Modes, apply_rows
from .space import Array, ChannelSpace, Fields


class Transforms:
    """Tables have [field, Fourier row, input mode, z node] layout."""

    def __init__(self, space: ChannelSpace, modes: Modes, op: Diagonal,
                 amplitude: float, weight: float) -> None:
        self.op, self.space, self.weight = op, space, weight
        xp = op.xp
        z, wz = space.quadrature
        self.weights = xp.asarray(wz*(space.length/len(space.x)))
        self.axial = op.axial@op.Z.T
        self.transverse = op.transverse@op.normal_basis(op.Z).T
        self.curl = xp.asarray(modes.curl)@op.Z.T
        self.potential = xp.asarray(modes.potential[1])
        a, bx, bz = space.background(space.x, z, amplitude)
        self.lift = xp.asarray(a), xp.asarray(bx), xp.asarray(bz)
        self.amplitude = amplitude
        self.background_energy = weight*space.length*amplitude**2*np.tanh(space.kappa)/(2*space.kappa)
        center = legvander(0., space.n+3).ravel()
        self.mid_axial = op.axial@xp.asarray(center)
        self.mid_normal = op.transverse[1]@op.normal_basis(xp.asarray(center))
        self.mid_lift = xp.asarray(space.background(space.x, np.array([0.]), amplitude)[2].ravel())

    def sample(self, vector: Array) -> Fields:
        op = self.op
        q = vector.reshape(op.shape)
        u, bx = op.matmul(op.X, op.rows(q, self.axial))
        w, bz = op.matmul(op.X, op.rows(q[:, op.partner], self.transverse))
        omega, j = op.matmul(op.X, op.rows(q, self.curl))
        return Fields(u, w, bx+self.lift[1], bz+self.lift[2], omega, j)

    def evaluate(self, vector: Array, x: Array, z: Array, modes: Modes | CompactModes) -> Fields:
        """Independent synthesis on user axes, ordered [x,z]."""
        if not isinstance(modes, Modes):
            raise TypeError('Dense synthesis requires dense modes')
        if (x.ndim != 1 or z.ndim != 1 or not np.isfinite(x).all()
                or not np.isfinite(z).all() or np.any(abs(z) > 1)):
            raise ValueError('Expected finite 1D axes with -1 <= z <= 1')
        space = self.space
        X, Z = space.fourier(x), legvander(z, space.n+3)
        q = vector.reshape(space.shape)
        u, bx = X@apply_rows(q, modes.axial)@Z.T
        dx = space.signed[:, None]*apply_rows(q, modes.potential)[:, space.partner]
        w, bz = X@dx@Z.T
        omega, j = X@apply_rows(q, modes.curl)@Z.T
        _, lx, lz = space.background(x, z, self.amplitude)
        return Fields(u, -w, bx+lx, bz+lz, omega, j)

    def center(self, vector: Array) -> tuple[Any, Any, Any]:
        op = self.op
        q = vector.reshape(op.shape)
        u, bx = (q*self.mid_axial).sum(axis=-1)@op.X.T
        bz = op.X@(q[1, op.partner]*self.mid_normal).sum(axis=-1)
        return u, bx, bz+self.mid_lift

    def magnetic_potential(self, vector: Array) -> Array:
        op = self.op
        alpha = apply_rows(vector.reshape(op.shape)[1], self.potential)
        return op.X@alpha@op.Z.T+self.lift[0]

    def _pair(self, field: Any, table: Any) -> Any:
        rows = self.op.matmul(self.op.X.T, field)*self.weights
        return self.op.rows(rows, table.swapaxes(-1, -2))

    def project(self, u: Array, w: Array, bx: Array, bz: Array) -> Array:
        """Project physical totals. Magnetic coordinates contain sqrt(weight)."""
        xp = self.op.xp
        ax = xp.stack((u, self.weight*(bx-self.lift[1])))
        tr = xp.stack((w, self.weight*(bz-self.lift[2])))
        return (self._pair(ax, self.axial)+self._pair(tr, self.transverse)[:, self.op.partner]).ravel()

    def load(self, fx: Any, fz: Any, g: Any) -> Array:
        """Vector momentum source and scalar potential source, tested against -Delta a."""
        u = self._pair(fx, self.axial[0])+self._pair(fz, self.transverse[0])[self.op.partner]
        a = self._pair(self.weight*g, self.curl[1])
        return self.op.xp.stack((u, a)).ravel()

    def nonlinear(self, vector: Array, c: float, m: float) -> Array:
        # B=(-a_z,a_x), j=-Delta a. The two j*(U dot grad a) terms have opposite
        # signs and identical quadrature because the magnetic weight is m/c.
        u, w, bx, bz, omega, j = self.sample(vector)
        return self.load(-c*omega*w-m*j*bz, c*omega*u+m*j*bx, c*(u*bz-w*bx))
