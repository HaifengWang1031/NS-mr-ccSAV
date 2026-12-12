"""A stationary top lid extended by the curl of a polynomial stream function."""
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

from .assembly import Array, Space
from .solenoidal import _size


def _check_samples(p: Polynomial, *, clamped: bool) -> None:
    """Compare Horner and Clenshaw evaluation on a grid clustered at both walls."""
    nodes = np.cos(np.linspace(0., np.pi, 2*p.degree()+3))
    values = p(nodes)
    # The power coefficient sum may dwarf the actual profile on [-1, 1].
    unit = np.finfo(float).eps*np.max(np.abs(values))
    if clamped and np.any(np.abs(values[[0, -1]]) > 128*unit):
        raise ValueError('Lid value and derivative must vanish at both endpoints')
    reference = p.convert(kind=Chebyshev)(nodes)
    if not np.isfinite(values).all() or not np.all(np.abs(values-reference) <= 64*nodes.size*unit):
        raise ValueError('Unstable lid polynomial or derivative on the reference interval')


class SolenoidalLid:
    """Lift g(xi) with psi = g(xi) ly t²(t-1), xi = 2x/lx-1 and t = y/ly."""

    def __init__(self, space: Space, profile: Polynomial | None = None) -> None:
        n = _size(space, 3)
        if profile is None:
            profile = Polynomial([1., 0., -2., 0., 1.])
        if not isinstance(profile, Polynomial) or profile.degree() > n+1:
            raise ValueError('Expected a Polynomial lid of degree at most size+1')
        for values in (profile.coef, profile.domain, profile.window):
            if values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
                raise ValueError('Lid polynomial must be finite and real')
        if profile.domain[0] == profile.domain[1] or profile.window[0] == profile.window[1]:
            raise ValueError('Degenerate lid polynomial mapping')
        self.space = space
        self.profile = profile.copy()
        self.profile.coef.flags.writeable = False
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                self._gx = self.profile.deriv()*(2/space.lx)
                self._gxx = self._gx.deriv()*(2/space.lx)
                _check_samples(self.profile, clamped=True)
                _check_samples(self._gx, clamped=True)
                _check_samples(self._gxx, clamped=False)
        except FloatingPointError as exc:
            raise ValueError('Nonfinite lid polynomial or derivative') from exc

    def _factors(self, x: Array, y: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Physical derivatives up to order two of the two factors in psi = g h."""
        xi, t = 2*np.asarray(x)/self.space.lx - 1, np.asarray(y)/self.space.ly
        h = self.space.ly*t**2*(t-1)
        return (self.profile(xi), self._gx(xi), self._gxx(xi),
                h, t*(3*t-2), (6*t-2)/self.space.ly)

    def velocity(self, x: Array, y: Array) -> tuple[Array, Array]:
        """Return (psi_y, -psi_x) on meshgrid(x, y), in [y, x] order."""
        g, gx, _, h, hy, _ = self._factors(x, y)
        return np.outer(hy, g), -np.outer(h, gx)

    def derivatives(self, x: Array, y: Array) -> tuple[Array, Array, Array, Array]:
        """Return u_x, u_y, v_x, v_y in physical coordinates."""
        g, gx, gxx, h, hy, hyy = self._factors(x, y)
        ux = np.outer(hy, gx)
        return ux, np.outer(hyy, g), -np.outer(h, gxx), -ux

    def samples(self, x: Array, y: Array) -> tuple[Array, Array, Array, Array]:
        """The common lifting interface requests (u, u_x, u_y, div)."""
        g, gx, _, _, hy, hyy = self._factors(x, y)
        u = np.outer(hy, g)
        return u, np.outer(hy, gx), np.outer(hyy, g), np.zeros_like(u)

    def loads(self) -> tuple[Array, Array, Array]:
        """Weak stiffness loads and the full zero divergence coefficient table."""
        x, _, y, _ = self.space.nodes()
        ux, uy, vx, vy = self.derivatives(x, y)
        n = self.space.size + 2
        return self.space.stiffness_load(ux, uy), self.space.stiffness_load(vx, vy), np.zeros((n, n))
