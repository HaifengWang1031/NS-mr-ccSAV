"""Factor channel synthesis into a modal rotation and shared Shen tables.

Only the modal rotation depends on the absolute Fourier index. After that
rotation the transverse derivative is a signed phase swap and the curl of
each potential is its negative second wall derivative plus wave² times itself.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.polynomial.legendre import legvander

from ._compact_modes import CompactModes
from .fields import Transforms
from .modes import Modes
from .space import Array, ChannelSpace, Fields, wall_basis

if TYPE_CHECKING:
    from ._compact_diagonal import CompactDiagonal


class _WallValues(NamedTuple):
    """Rows are unrotated Shen modes, columns are wall-normal points."""

    axial: Any
    psi: Any
    vorticity: Any
    bx: Any
    flux: Any
    current: Any


def _tables(space: ChannelSpace, z: Array, xp: Any) -> _WallValues:
    # The zero velocity row uses b_j, just like the magnetic potential.
    # Select any nonzero wave for p_j, then remove its Fourier curl term.
    axial, psi, omega = space.raw(False, 1)
    omega -= space.kappa**2*psi
    bx, flux, current = space.raw(True, 0)
    basis = legvander(z, space.n+3)
    return _WallValues(*(xp.asarray(np.ascontiguousarray(a.T@basis.T))
                         for a in (axial, psi, omega, bx, flux, current)))


class CompactTransforms(Transforms):
    """Energy-adjoint maps with six shared wall tables, independent of K."""

    op: CompactDiagonal

    def __init__(self, space: ChannelSpace, op: CompactDiagonal, amplitude: float, weight: float) -> None:
        self.space, self.op, self.weight, self.amplitude = space, op, weight, amplitude
        xp = op.xp
        z, wz = space.quadrature
        self.weights = xp.asarray(wz*(space.length/len(space.x)))
        self.wall = _tables(space, z, xp)
        self.wave2 = op.wave**2
        self.lift = tuple(xp.asarray(a) for a in space.background(space.x, z, amplitude))
        self.background_energy = weight*space.length*amplitude**2*np.tanh(space.kappa)/(2*space.kappa)
        self._center_tables()

    def _center_tables(self) -> None:
        """Pre-project the two centerline probes once for accepted-node diagnostics."""
        op, space = self.op, self.space
        z = np.array([0.])
        mid = _tables(space, z, op.xp)
        probe = op.xp.empty(op.shape)
        probe[0], probe[1] = mid.axial[:, 0], mid.bx[:, 0]
        probe[0, 0] = mid.flux[:, 0]
        self.mid_axial = op.adjoint(probe)
        probe[0] = 0.
        probe[1] = op.wave*mid.flux[:, 0]
        self.mid_normal = op.adjoint(probe)[1]
        self.mid_lift = op.xp.asarray(space.background(space.x, z, self.amplitude)[2].ravel())

    def center(self, vector: Array) -> tuple[Any, Any, Any]:
        op = self.op
        q = vector.reshape(op.shape)
        u, bx = op.matmul((q*self.mid_axial).sum(axis=-1), op.X.T)
        normal = (q[1, op.partner]*self.mid_normal).sum(axis=-1, keepdims=True)
        return u, bx, op.matmul(op.X, normal)[:, 0]+self.mid_lift

    def _synthesize(self, vector: Array, x_basis: Any, wall: _WallValues, bx: Any, bz: Any) -> Fields:
        op = self.op
        mat = op.matmul
        velocity, magnetic = op.expand(vector.reshape(op.shape))
        psi = mat(velocity, wall.psi)
        flux = mat(magnetic, wall.flux)
        u = mat(velocity, wall.axial)
        omega = mat(velocity, wall.vorticity)+self.wave2*psi
        # The mean velocity itself is a Dirichlet profile, with curl -u'.
        u[:1] = mat(velocity[:1], wall.flux)
        omega[:1] = mat(velocity[:1], wall.bx)
        return Fields(mat(x_basis, u),
                      mat(x_basis, -op.wave*psi[op.partner]),
                      mat(x_basis, mat(magnetic, wall.bx))+bx,
                      mat(x_basis, op.wave*flux[op.partner])+bz,
                      mat(x_basis, omega),
                      mat(x_basis, mat(magnetic, wall.current)+self.wave2*flux))

    def sample(self, vector: Array) -> Fields:
        return self._synthesize(vector, self.op.X, self.wall, self.lift[1], self.lift[2])

    def evaluate(self, vector: Array, x: Array, z: Array, modes: Modes | CompactModes) -> Fields:
        if not isinstance(modes, CompactModes) or modes.space != self.space:
            raise TypeError('Compact synthesis requires matching compact modes')
        if (x.ndim != 1 or z.ndim != 1 or not np.isfinite(x).all()
                or not np.isfinite(z).all() or np.any(abs(z) > 1)):
            raise ValueError('Expected finite 1D axes with -1 <= z <= 1')
        xp = self.op.xp
        _, bx, bz = self.space.background(x, z, self.amplitude)
        return self._synthesize(vector, xp.asarray(self.space.fourier(x)),
                                _tables(self.space, z, xp), xp.asarray(bx), xp.asarray(bz))

    def canonical(self, vector: Array) -> tuple[Array, Array]:
        """Ordinary Legendre coefficients for archival, with axial mean in row zero."""
        op = self.op
        velocity, magnetic = op.expand(vector.reshape(op.shape))
        p = op.xp.asarray(wall_basis(self.space.n, clamped=True))
        b = op.xp.asarray(wall_basis(self.space.n, clamped=False))
        stream = op.matmul(velocity, p.T)
        stream[:1] = op.matmul(velocity[:1], b.T)
        return stream, op.matmul(magnetic, b.T)

    def magnetic_potential(self, vector: Array) -> Array:
        op = self.op
        magnetic = op.expand(vector.reshape(op.shape))[1]
        return op.matmul(op.X, op.matmul(magnetic, self.wall.flux))+self.lift[0]

    def _weighted(self, values: Any) -> Any:
        return self.op.matmul(self.op.X.T, values)*self.weights

    def _momentum(self, fx: Any, fz: Any) -> Any:
        op, wall = self.op, self.wall
        axial = self._weighted(fx)
        normal = (-op.wave*self._weighted(fz))[op.partner]
        result = op.matmul(axial, wall.axial.T)+op.matmul(normal, wall.psi.T)
        result[:1] = op.matmul(axial[:1], wall.flux.T)
        return result

    def project(self, u: Array, w: Array, bx: Array, bz: Array) -> Array:
        op, wall = self.op, self.wall
        axial = self._weighted(bx-self.lift[1])
        normal = (op.wave*self._weighted(bz-self.lift[2]))[op.partner]
        magnetic = op.matmul(axial, wall.bx.T)+op.matmul(normal, wall.flux.T)
        return op.adjoint(op.xp.stack((self._momentum(u, w), self.weight*magnetic))).ravel()

    def load(self, fx: Any, fz: Any, g: Any) -> Array:
        """The magnetic test function is the full current, including its wave² term."""
        op, wall = self.op, self.wall
        source = self.weight*self._weighted(g)
        magnetic = op.matmul(source, wall.current.T)+self.wave2*op.matmul(source, wall.flux.T)
        return op.adjoint(op.xp.stack((self._momentum(fx, fz), magnetic))).ravel()
