"""Independent primitive-form checks for closed-box Legendre MHD."""

from collections.abc import Callable

import numpy as np
import pytest
import sympy as sy
from numpy.polynomial.legendre import legder, leggrid2d, legvander

from solver.integrate import integrate
from solver.schemes.sdirk3 import SDIRK3
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd import LegendreMHD, LegendreMHDState


SPACE = Space(8, 1.5, 1.)
NU, ETA = .02, .035
Exact = Callable[[Array, Array, float], tuple[Array, ...]]


@pytest.fixture(scope='module')
def exact() -> Exact:
    """Nonparallel curls represented exactly in space, with a nonzero pressure gradient."""
    x, y, t = sy.symbols('x y t')
    X, Y = x/sy.Rational(str(SPACE.lx)), y/sy.Rational(str(SPACE.ly))
    f, g = X*(1-X), Y*(1-Y)
    psi = 20*f**2*g**2*(1+X)*(1-Y/2)*sy.exp(-t)
    # Each factor of a and its second derivative vanish at both endpoints.
    a = (f+f**2)*(g+g**2)*sy.exp(-2*t)
    p = (X-Y)*sy.cos(t)
    u, v, bx, by = psi.diff(y), -psi.diff(x), a.diff(y), -a.diff(x)

    def balance(q: sy.Expr, other: sy.Expr, diffusivity: float) -> sy.Expr:
        return (q.diff(t) - diffusivity*(q.diff(x, 2)+q.diff(y, 2))
                + u*q.diff(x) + v*q.diff(y) - bx*other.diff(x) - by*other.diff(y))

    fields = (u, v, bx, by, balance(u, bx, NU)+p.diff(x), balance(v, by, NU)+p.diff(y),
              balance(bx, u, ETA), balance(by, v, ETA))
    return sy.lambdify((x, y, t), fields, 'numpy', cse=True)


def test_unforced_exchange_and_off_grid_wall_traces(exact: Exact) -> None:
    model = LegendreMHD(SPACE, NU, ETA)
    fields = exact(model.x, model.y, 0.)[:4]
    z = model.project(*fields)
    np.testing.assert_allclose(model.sample(z)[:4], fields, atol=1e-13, rtol=0.)
    load = model.nonlinear(z)
    cut = 2*SPACE.velocity_dofs
    velocity_work = z[:cut] @ load[:cut]
    magnetic_work = z[cut:] @ load[cut:]
    assert abs(velocity_work) > 1e-7
    assert abs(velocity_work+magnetic_work) < 1e-14

    initial: LegendreMHDState = model.state(0., z)
    result = integrate(model, SDIRK3(), initial, [.001, .003])
    assert result.status == 'complete', result.error
    energy = [d['total_energy'] for d in result.diagnostics]
    assert energy[0] == pytest.approx(.5*np.sum(model.weight*np.square(fields)), abs=1e-13)
    assert 0. < energy[-1] < energy[0]

    # Fit all four physical components separately, independent of the potential
    # representation and the solver's divergence and differentiation matrices.
    px = np.linalg.pinv(legvander(2*model.x[:, 0]/SPACE.lx-1, SPACE.size+1))
    py = np.linalg.pinv(legvander(2*model.y[0, :]/SPACE.ly-1, SPACE.size+1))
    u, v, bx, by = (px @ q @ py.T for q in model.sample(model.vector(result.final))[:4])
    xs, ys = np.linspace(-1, 1, 27), np.linspace(-1, 1, 31)
    for left, right in ((u, v), (bx, by)):
        dx = legder(left, axis=0, scl=2/SPACE.lx)
        dy = legder(right, axis=1, scl=2/SPACE.ly)
        np.testing.assert_allclose(leggrid2d(xs, ys, dx)+leggrid2d(xs, ys, dy), 0., atol=1e-11)
    for q in (u, v, bx):
        np.testing.assert_allclose(leggrid2d([-1, 1], ys, q), 0., atol=1e-12)
    for q in (u, v, by):
        np.testing.assert_allclose(leggrid2d(xs, [-1, 1], q), 0., atol=1e-12)
    assert np.max(np.abs(leggrid2d(xs, [-1, 1], bx))) > .1


@pytest.mark.parametrize(('scheme', 'backend'), [
    (SDIRK3(), 'direct'), (SDIRK3MRSAV(gamma=1.), 'woodbury'),
])
def test_forced_velocity_and_magnetic_field_are_third_order(
    exact: Exact, scheme: SDIRK3 | SDIRK3MRSAV, backend: str,
) -> None:
    model = LegendreMHD(SPACE, NU, ETA, linear_solver=backend)
    model.force = lambda t: model.load(*exact(model.x, model.y, t)[4:])
    initial = model.state(0., model.project(*exact(model.x, model.y, 0.)[:4]))
    target = np.asarray(exact(model.x, model.y, .2)[:4])
    errors = []
    for steps in (10, 20):
        result = integrate(model, scheme, initial, [.2/steps]*steps)
        assert result.status == 'complete', result.error
        assert len(result.stages) == steps
        assert result.final.t == pytest.approx(.2, abs=1e-14)
        for row in result.diagnostics:
            assert 0. <= row['divergence_inf'] < 1e-11
            assert 0. <= row['magnetic_divergence_inf'] < 1e-11
        for stages in result.stages:
            assert len(stages) == 4
            for stage in stages:
                assert stage['correction_count'] == (2 if isinstance(scheme, SDIRK3MRSAV) else 0)
                for key in ('residual', 'scalar_residual', 'continuity_residual', 'divergence_inf'):
                    assert 0. <= stage[key] < 1e-11
        error = np.asarray(model.sample(model.vector(result.final))[:4])-target
        squared = np.sum(model.weight*error**2, axis=(1, 2))
        errors.append(np.sqrt([sum(squared[:2]), sum(squared[2:])]))
    rates = np.log2(errors[0]/errors[1])
    assert np.all((2.9 < rates) & (rates < 3.1)), (errors, rates)
    assert np.max(errors[1]) < 5e-9


def test_responses_and_invalid_states() -> None:
    model = LegendreMHD(SPACE, NU, ETA)
    rng = np.random.default_rng(47)
    f = rng.normal(size=3*SPACE.velocity_dofs)
    rhs = [f, 1.e-4*f[::-1]]
    results = model.solve_columns(rhs, mass=.8, viscosity=.014)
    for load, response in zip(rhs, results, strict=True):
        z = response.velocity
        lhs = .8*model.mass(z) + .014*model.apply_K(z) + model.apply_G(response.pressure)
        np.testing.assert_allclose(lhs, load, atol=1.e-11, rtol=0.)
        assert response.divergence_inf < 1.e-11
    assert model.solve_columns([], mass=1., viscosity=0.) == []
    with pytest.raises(ValueError):
        model.state(0., f)
    state = model.state(0., results[0].velocity)
    state.a[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.vector(state)
    with pytest.raises(ValueError):
        model.solve_columns([f, f+1j], mass=1., viscosity=0.)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        LegendreMHD(SPACE, NU, eta=0.)
    model.close()


def test_shared_schemes_keep_a_gradient_force_at_rest() -> None:
    from solver.schemes.registry import SCHEMES, make_scheme

    model = LegendreMHD(SPACE, NU, ETA)
    model.force = lambda t: model.load(2*model.x, 1., 0., 0.)
    initial = model.state(0., model.project(0., 0., 0., 0.))
    for name in SCHEMES:
        result = integrate(model, make_scheme(name), initial, [.01, .02])
        assert result.status == 'complete', (name, result.error)
        np.testing.assert_allclose(model.vector(result.final), 0., atol=1.e-12)


def test_uniform_background_field_enters_total_rotational_load() -> None:
    """A uniform imposed field shifts both the Lorentz force and the EMF."""
    space = Space(11, 1.8, 1.3)
    bx0, by0 = .23, -.17
    model = LegendreMHD(space, NU, ETA, linear_solver='woodbury',
                        background_bx=bx0, background_by=by0)
    rng = np.random.default_rng(1207)
    reduced = rng.normal(size=model.stokes.Z.shape[1])
    uv = model.stokes.Z @ reduced
    z = np.concatenate((.02*uv, .001*rng.normal(size=model.modes)))
    x, wx, y, wy = space.nodes(extra=space.size+5)
    u, v, bx, by, omega, j = model.evaluate(model.state(0., z), x, y)
    w = np.outer(wx, wy)
    px, py = space.velocity_values(x, y)
    basis = np.eye(space.size+2, space.size) - np.eye(space.size+2, space.size, k=-2)

    def second(nodes: Array, length: float) -> Array:
        derivative = np.polynomial.legendre.legder(basis, 2, scl=2/length)
        return np.asarray(np.polynomial.legendre.legval(2*nodes/length-1, derivative), dtype=np.float64)

    fx, fy = w*(j*by-omega*v), w*(omega*u-j*bx)
    emf = w*(u*by-v*bx)
    expected = np.stack((px @ fx @ py.T, px @ fy @ py.T,
                         second(x, space.lx) @ emf @ py.T + px @ emf @ second(y, space.ly).T))
    load, work = model.nonlinear_with_lifting(z)
    np.testing.assert_allclose(load, expected.ravel(), atol=2e-13, rtol=2e-13)
    assert work == 0.
    assert abs(z @ load) < 2e-13

    # A uniform total field alone is an exact stationary state.
    constant = model.project(0., 0., bx0, by0)
    np.testing.assert_allclose(constant, 0., atol=1e-14)
    uniform = model.project(0., 0., bx0, by0)
    np.testing.assert_allclose(model.nonlinear(uniform), 0., atol=1e-14)
    _, _, bx_s, by_s, _, _ = model.sample(uniform)
    np.testing.assert_allclose(bx_s, bx0, atol=1e-14)
    np.testing.assert_allclose(by_s, by0, atol=1e-14)
    model.close()
