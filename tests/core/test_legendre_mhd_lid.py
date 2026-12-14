"""Stationary advective-form solution with nonzero lid current and imposed flux."""
import numpy as np
from numpy.polynomial import Polynomial
import pytest
import sympy as sy

from solver.integrate import integrate
from solver.schemes.sdirk3 import SDIRK3
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd_lid import LegendreMHDLid
from solver.spectral.solenoidal_lifting import SolenoidalLid


SPACE = Space(8, 1.5, .9)
NU, ETA, B0 = .02, .1, .125
Steady = tuple[LegendreMHDLid, Array, tuple[Array, ...]]


@pytest.fixture(scope='module')
def steady() -> Steady:
    """The lid profile and its first two derivatives vanish on the side walls."""
    lid = SolenoidalLid(SPACE, Polynomial([1., 0., -3., 0., 3., 0., -1.]))
    model = LegendreMHDLid(SPACE, NU, ETA, vertical_field=B0, lid=lid)
    x, y = sy.symbols('x y')
    lx, ly, b, eta = (sy.Rational(str(q)) for q in (SPACE.lx, SPACE.ly, B0, ETA))
    xi, s = 2*x/lx-1, y/ly
    g = (1-xi**2)**3
    psi = ly*g*s**2*(s-1)
    a = b*ly**2/(6*eta)*g*s**3*(1-s)
    u, v, bx, by = psi.diff(y), -psi.diff(x), a.diff(y), b-a.diff(x)

    def balance(q: sy.Expr, other: sy.Expr, diffusivity: float) -> sy.Expr:
        return (u*q.diff(x) + v*q.diff(y) - bx*other.diff(x) - by*other.diff(y)
                - diffusivity*(q.diff(x, 2)+q.diff(y, 2)))

    fields = (u, v, bx, by, balance(u, bx, NU), balance(v, by, NU),
              balance(bx, u, ETA), balance(by, v, ETA))
    values = sy.lambdify((x, y), fields, 'numpy', cse=True)(model.x, model.y)
    z = model.project(*values[:4])
    load = model.load(*values[4:])
    model.force = lambda t: load
    return model, z, values[:4]


def test_imposed_flux_and_zero_lab_electric_field_at_walls(steady: Steady) -> None:
    model, z, fields = steady
    np.testing.assert_allclose(model.sample(z)[:4], fields, atol=1e-13, rtol=0.)
    xs, ys = np.linspace(0., SPACE.lx, 29), np.linspace(0., SPACE.ly, 19)
    u, v, bx, by, _, current = model.evaluate(model.state(0., z), xs, ys)
    g = (1-(2*xs/SPACE.lx-1)**2)**3
    np.testing.assert_allclose(u[:, -1], g, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(v[:, -1], 0., atol=1e-13)
    np.testing.assert_allclose(by[:, [0, -1]], B0, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(bx[[0, -1], :], 0., atol=1e-13)
    np.testing.assert_allclose(bx[:, -1], -B0*SPACE.ly/(6*ETA)*g, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(current[:, -1], B0/ETA*g, atol=1e-11, rtol=0.)
    electric = ETA*current - (u*by-v*bx)
    np.testing.assert_allclose(electric[:, [0, -1]], 0., atol=1e-12)
    np.testing.assert_allclose(electric[[0, -1], :], 0., atol=1e-12)


def test_induction_balance_and_nonzero_lifting_work(steady: Steady) -> None:
    model, z, _ = steady
    nonlinear, work = model.nonlinear_with_lifting(z)
    # The physical velocity equals its lift. Integrating j*(u*By-v*Bx)
    # exactly over the rectangle gives the entire nonlinear lifting work.
    assert work == pytest.approx(38154/4379375, abs=1e-13, rel=0.)
    assert abs(z @ nonlinear + work) < 1e-13
    residual = NU*model.apply_K(z) + nonlinear - model.force(0.)
    np.testing.assert_allclose(residual[2*SPACE.velocity_dofs:], 0., atol=1e-11)


@pytest.mark.parametrize('scheme', [SDIRK3(), SDIRK3MRSAV(gamma=1.)])
def test_forced_lid_equilibrium_survives_unequal_steps(steady: Steady, scheme: SDIRK3 | SDIRK3MRSAV) -> None:
    model, z, fields = steady
    result = integrate(model, scheme, model.state(0., z), [.003, .009])
    assert result.status == 'complete', result.error
    assert abs(result.final.r) < 1e-13
    final = model.vector(result.final)
    np.testing.assert_allclose(final, z, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(model.sample(final)[:4], fields, atol=1e-12, rtol=0.)
