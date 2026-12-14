"""Manufactured Bandaru fields in primitive variables and independent L2 checks."""
from collections.abc import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest
import sympy as sy

from solver.fourier_legendre import ChannelSpace, FourierLegendreMHD
from solver.fourier_legendre.space import Array
from solver.integrate import integrate
from solver.schemes.sdirk3 import SDIRK3
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


KAPPA, BETA, NU, Q, AMPLITUDE = 1.2, 2., .02, .8, .2
Exact = Callable[[Array, Array, float], tuple[Array, ...]]

# A single overresolved grid, distinct from every model's assembly nodes.
LENGTH = 2*np.pi/KAPPA
X = LENGTH*(np.arange(67)+.5)/67
Z, W = leggauss(43)


def _model(kmax: int, n: int) -> FourierLegendreMHD:
    return FourierLegendreMHD(ChannelSpace(kmax, n, KAPPA), beta=BETA, epsilon=NU,
                              Q=Q, drive=0., wall_amplitude=AMPLITUDE)


def _errors(fields: tuple[Array, ...], reference: tuple[Array, ...]) -> Array:
    difference = np.asarray(fields[:4])-np.asarray(reference[:4])
    squared = (LENGTH/len(X))*np.sum(W*difference**2, axis=(1, 2))
    return np.sqrt(squared.reshape(2, 2).sum(axis=1))


@pytest.fixture(scope='module')
def manufactured() -> Exact:
    """Resolved perturbations with mean flow, mean magnetic mode and periodic pressure."""
    x, z, t = sy.symbols('x z t')
    k, beta, nu, q, amplitude = (sy.Rational(str(v)) for v in (KAPPA, BETA, NU, Q, AMPLITUDE))
    theta, r = k*x, 1-z*z
    psi = sy.exp(-t)*((z-z**3/3)/5+r**2*(sy.sin(theta)+sy.cos(2*theta)/4)/10)
    # H = r+r²/4 has H'' = -3r. Thus both alpha and j vanish at each wall.
    alpha = sy.exp(-2*t)*(r+r**2/4)*(1+4*sy.cos(theta)+4*sy.sin(2*theta)/5)/80
    a = amplitude*sy.sin(theta)*sy.cosh(k*z)/(k*sy.cosh(k)) + alpha
    u, w, bx, bz = psi.diff(z), -psi.diff(x), -a.diff(z), a.diff(x)
    p = sy.cos(t)*(1+z)*sy.sin(3*theta)
    j = -alpha.diff(x, 2)-alpha.diff(z, 2)

    def transport(v: sy.Expr) -> sy.Expr:
        return v.diff(t)+(u*v.diff(x)+w*v.diff(z))/(beta*k)

    def momentum(v: sy.Expr, axis: sy.Symbol) -> sy.Expr:
        return (transport(v)-nu*(v.diff(x, 2)+v.diff(z, 2))
                + p.diff(axis)-(k/q)*j*a.diff(axis))

    terms = (u, w, bx, bz, momentum(u, x), momentum(w, z), transport(a)+j/beta)
    return sy.lambdify((x, z, t), terms, 'numpy', cse=True)


@pytest.mark.parametrize('scheme', [SDIRK3(), SDIRK3MRSAV(gamma=1.)])
def test_coupled_manufactured_solution_is_third_order(
        manufactured: Exact, scheme: SDIRK3 | SDIRK3MRSAV) -> None:
    # The stream function and magnetic perturbation have wall degree at most four. Six modes
    # resolve both exactly while keeping stiff high modes out of the coarse-step
    # transition, which delays the asymptotic time order at higher resolution.
    model = _model(6, 6)
    model.force = lambda t: model.load(*manufactured(model.x, model.z, t)[4:])
    initial = model.state(0., model.project(*manufactured(model.x, model.z, 0.)[:4]))
    reference = manufactured(X[:, None], Z[None, :], 0.)
    assert np.max(_errors(model.evaluate(initial, X, Z), reference)) < 1.e-13
    target = manufactured(X[:, None], Z[None, :], .2)
    errors = []
    for steps in (40, 80, 160):
        run = integrate(model, scheme, initial, [.2/steps]*steps)
        assert run.status == 'complete', run.error
        assert run.final.t == pytest.approx(.2, abs=1.e-14)
        errors.append(_errors(model.evaluate(run.final, X, Z), target))
    rates = np.log2(np.array(errors[:-1])/np.array(errors[1:]))
    assert np.all((2.8 < rates) & (rates < 3.2)), (errors, rates)
    assert np.max(errors[-1]) < 5.e-11


def _smooth(x: Array, z: Array) -> tuple[Array, ...]:
    """Nonpolynomial stream function and magnetic potential with infinite Fourier support."""
    theta, r = KAPPA*x, 1-z*z
    wave = np.exp(.7*np.sin(theta))
    shape = np.cos(np.pi*z)+np.sin(np.pi*z)/3
    derivative = np.pi*(-np.sin(np.pi*z)+np.cos(np.pi*z)/3)
    u = wave*(r**2*derivative-4*z*r*shape)
    w = -.7*KAPPA*np.cos(theta)*wave*r**2*shape
    # alpha = exp(.7 cos(theta)) cos(3 pi z/2), with zero current on both walls.
    factor = np.exp(.7*np.cos(theta))
    h = 1.5*np.pi
    bx = (h*factor*np.sin(h*z)
          - AMPLITUDE*np.sin(theta)*np.sinh(KAPPA*z)/np.cosh(KAPPA))
    bz = (-.7*KAPPA*np.sin(theta)*factor*np.cos(h*z)
          + AMPLITUDE*np.cos(theta)*np.cosh(KAPPA*z)/np.cosh(KAPPA))
    return u, w, bx, bz


@pytest.mark.parametrize('levels', [
    [(k, 20) for k in (2, 5, 8, 11)],
    [(13, n) for n in (4, 8, 12, 16)],
], ids=['fourier', 'legendre'])
def test_spatial_projection_converges_in_each_direction(levels: list[tuple[int, int]]) -> None:
    target = _smooth(X[:, None], Z[None, :])
    errors = []
    for kmax, n in levels:
        model = _model(kmax, n)
        state = model.state(0., model.project(*_smooth(model.x, model.z)))
        errors.append(_errors(model.evaluate(state, X, Z), target))
    assert np.all(np.array(errors[1:]) < .2*np.array(errors[:-1])), errors
    assert np.max(errors[-1]) < 1.e-6
