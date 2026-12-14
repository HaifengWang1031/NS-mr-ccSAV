"""Moving-lid Stokes, nonlinear work and homogeneous correction fields."""
import numpy as np
from numpy.polynomial import Legendre, Polynomial
import pytest
import sympy as sy

from solver.spectral import quadrature
from solver.spectral.assembly import Space
from solver.spectral.solenoidal_lifting import SolenoidalLid
from solver.spectral.solenoidal_model import SolenoidalModel


@pytest.mark.parametrize('n,with_lid,folded', [(9, False, False), (9, True, True), (10, False, True)])
def test_flux_matches_overintegrated_advection_at_the_highest_modes(monkeypatch, n, with_lid, folded):
    """Check all momentum rows, including the gradient part used for pressure."""
    if folded:
        monkeypatch.setattr(quadrature, '_SYMMETRIC_CONVECTION_MIN_SIZE', n)
    space = Space(n, 1.5, .75)
    lid = SolenoidalLid(space) if with_lid else None
    model = SolenoidalModel(space, .1, lifting=lid, dealias=3)
    velocity = model.stokes.Z @ np.random.default_rng(781).normal(size=(n-2)**2) * .02
    # Differentiate the velocity on a denser grid, never the test functions.
    ref = quadrature.QuadraturePlan.build(space, extra=2*n)
    cu, cv = velocity.reshape(2, n, n)
    u, ux, uy = ref.sample(cu)
    v, vx, vy = ref.sample(cv)
    if lid is not None:
        gu, gv = lid.velocity(ref.x, ref.y)
        gx, gy, hx, hy = lid.derivatives(ref.x, ref.y)
        u, v = u+gu, v+gv
        ux, uy, vx, vy = ux+gx, uy+gy, vx+hx, vy+hy
    ax, ay = u*ux+v*uy, u*vx+v*vy
    expected = np.stack([ref.project(ax), ref.project(ay)]).reshape(2, -1)
    expected_work = float(np.sum(ref.weight*(ax*gu+ay*gv))) if lid is not None else 0.
    actual, work = model.nonlinear_with_lifting(velocity)
    np.testing.assert_allclose((model.mass @ actual.reshape(2, -1).T).T, expected, atol=2e-14, rtol=0)
    assert abs(work-expected_work) < 2e-14
    assert abs(model.inner(actual, velocity)+work) < 2e-14


def test_fixed_lid_self_advection_preserves_the_high_order_skew_projection():
    """A tangential trace can amplify quadrature roundoff in the Riesz coefficients."""
    space = Space(256)
    lid = SolenoidalLid(space)
    model = SolenoidalModel(space, .01, lifting=lid, recover_pressure=False)
    velocity = model.stokes.Z[:, 0].toarray().ravel() * .2
    plan = model._quadrature.get(model.quadrature_extra)
    u, v, ux, uy, vx, vy = model._sample_velocity(velocity, plan)
    ref_u = plan._riesz_skew(u*ux+v*uy, u*u, u*v)
    ref_v = plan._riesz_skew(u*vx+v*vy, u*v, v*v)
    np.testing.assert_allclose(model.nonlinear(velocity), np.stack((ref_u, ref_v)).ravel(),
                               atol=2.e-11, rtol=0.)
    assert model.nonlinear_with_lifting(model.zero_velocity())[1] == 0.
    model.close()


def test_polynomial_lid_is_a_solenoidal_extension_on_a_rectangle():
    space = Space(5, 1.3, .8)
    # This asymmetric profile reaches the supported degree n+1.
    profile = Polynomial([1., 0., -2., 0., 1.])*Polynomial([1., .3, .5])
    lid = SolenoidalLid(space, profile)
    x, y = np.linspace(0., space.lx, 17), np.linspace(0., space.ly, 13)
    u, v = lid.velocity(x, y)
    ux, uy, vx, vy = lid.derivatives(x, y)
    np.testing.assert_allclose(u[-1], profile(2*x/space.lx-1), atol=2e-14)
    np.testing.assert_allclose(u[0], 0., atol=2e-14)
    np.testing.assert_allclose(v[[0, -1]], 0., atol=2e-14)
    for field in (u, v):
        np.testing.assert_allclose(field[:, [0, -1]], 0., atol=2e-14)
    assert np.max(np.abs(v)) > .1 and np.max(np.abs(vx)) > .1
    np.testing.assert_allclose(ux+vy, 0., atol=2e-14)
    np.testing.assert_allclose(lid.samples(x, y), (u, ux, uy, ux+vy), atol=2e-14)
    bx, by, div = lid.loads()
    assert bx.shape == by.shape == (5, 5) and div.shape == (7, 7)
    np.testing.assert_array_equal(div, 0.)


@pytest.mark.parametrize('profile', [
    lambda x: (1-x*x)**2, Polynomial([0., 0., 1., 0., -2., 0., 1.]),
    Polynomial([1.]), Polynomial([1., 0., -1.]), Polynomial([np.nan]), Polynomial([1j]),
    Polynomial([1.e307, 0., -2.e307, 0., 1.e307]),
], ids=['callable', 'degree', 'trace', 'slope', 'nonfinite', 'complex', 'derivative-overflow'])
def test_rejects_nonpolynomial_unresolved_and_unclamped_profiles(profile):
    with pytest.raises(ValueError):
        SolenoidalLid(Space(4), profile)


def test_large_power_coefficients_cannot_mask_side_wall_errors():
    envelope = Polynomial([1., 0., -1.])
    # The first profile equals one at the corners. The second is clamped in
    # exact arithmetic but unreliable in the supplied power representation.
    for p in (envelope**48 + 1., envelope**2*Legendre.basis(42).convert(kind=Polynomial)):
        with pytest.raises(ValueError):
            SolenoidalLid(Space(p.degree()-1), p)
    # Endpoint values alone miss cancellation in the interior.
    with pytest.raises(ValueError):
        SolenoidalLid(Space(95), envelope**48)
    # A well-resolved profile of the same degree remains admissible.
    SolenoidalLid(Space(95), envelope**2*Polynomial.basis(92))


def test_clamped_profile_allows_low_order_roundoff():
    p = Polynomial([1., 0., -2., 0., 1.])*Polynomial([1., .3])
    p.coef[1] += 4*np.finfo(float).eps
    lid = SolenoidalLid(Space(4), p)
    u, v = lid.velocity(np.array([0., 1.]), np.array([.5, 1.]))
    np.testing.assert_allclose([u, v], 0., atol=5e-15)


def test_lid_and_velocity_must_use_the_same_rectangle():
    with pytest.raises(ValueError):
        SolenoidalModel(Space(4), .1, lifting=SolenoidalLid(Space(4, lx=2.)))


def test_manufactured_stokes_and_nonlinear_work_of_the_total_field():
    space = Space(6, 1.5, .75)
    lid = SolenoidalLid(space)
    model = SolenoidalModel(space, .1, lifting=lid)
    # An asymmetric interior vortex with the default lid trace. Differentiate
    # the total stream function independently of the lifting implementation.
    x, y = sy.symbols('x y')
    xi, t = 4*x/3-1, 4*y/3
    psi = sy.Rational(3, 4)*(1-xi**2)**2*t**2*(t-1)*(1+xi*(1-t))
    u, v = sy.diff(psi, y), -sy.diff(psi, x)
    pressure = xi*(2*t-1)

    def field(q):
        return sy.lambdify((x, y), q, 'numpy', cse=True)

    forces = [-model.nu*(sy.diff(q, x, 2)+sy.diff(q, y, 2)) + sy.diff(pressure, axis)
              for q, axis in [(u, x), (v, y)]]
    rhs = np.concatenate([model.project(field(q)) for q in forces])
    solution = model.solve(rhs, mass=0., viscosity=model.nu)
    assert solution.residual < 1e-12 and solution.divergence_inf < 1e-12
    np.testing.assert_allclose(model.apply_D(solution.velocity), 0., atol=1e-12)
    projected = model.project_velocity(field(u), field(v))
    np.testing.assert_allclose(solution.velocity, projected, atol=1e-12, rtol=0)
    xs, ys = np.linspace(0., space.lx, 19), np.linspace(0., space.ly, 17)
    modes = solution.velocity.reshape(2, space.size, space.size)
    for c, trace, q in zip(modes, lid.velocity(xs, ys), (u, v), strict=True):
        total = space.evaluate(c, xs, ys) + trace
        np.testing.assert_allclose(total, field(q)(*np.meshgrid(xs, ys)), atol=1e-12, rtol=0)
    expected_p = np.zeros((space.size+2, space.size+2))
    expected_p[1, 1] = 1.
    np.testing.assert_allclose(solution.pressure, expected_p.ravel(), atol=1e-12, rtol=0)

    # Impermeability and zero divergence make the skew form equal to advection.
    advection = [field(u*sy.diff(q, x)+v*sy.diff(q, y)) for q in (u, v)]
    exact = np.concatenate([model.project(q) for q in advection])
    nonlinear, work = model.nonlinear_with_lifting(solution.velocity)
    np.testing.assert_allclose(nonlinear, exact, atol=1e-12, rtol=0)
    # Exact integral of ((U.grad)U) dot curl(psi_lid) on this rectangle.
    assert work == pytest.approx(3424/945945, abs=1e-13, rel=0)
    assert abs(model.inner(nonlinear, solution.velocity) + work) < 1e-13


@pytest.mark.parametrize('linear_solver', ['direct', 'woodbury'])
def test_only_first_response_carries_lid_stiffness(linear_solver):
    space = Space(6, 1.3, .8)
    model = SolenoidalModel(space, .1, lifting=SolenoidalLid(space), linear_solver=linear_solver)
    zero = model.zero_velocity()
    load = np.random.default_rng(8).normal(size=zero.shape)
    driven, correction, unforced = model.solve_columns([zero, load, zero], mass=1., viscosity=.01)
    reference = SolenoidalModel(space, .1).solve(load, mass=1., viscosity=.01)
    assert np.max(np.abs(driven.velocity)) > 1e-3
    np.testing.assert_allclose(correction.velocity, reference.velocity, atol=2e-13, rtol=0)
    np.testing.assert_allclose(correction.pressure, reference.pressure, atol=2e-12, rtol=0)
    np.testing.assert_array_equal(unforced.velocity, zero)
    np.testing.assert_array_equal(unforced.pressure, model.zero_pressure())
