"""Full pressure and homogeneous curl equations are two views of the same response."""
import numpy as np
import pytest
from numpy.polynomial import Legendre

from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.solenoidal_lifting import SolenoidalLid
from solver.spectral.solenoidal_model import SolenoidalModel
from solver.spectral.lifting import LidLifting


@pytest.mark.parametrize('linear_solver', ['direct', 'woodbury'])
@pytest.mark.parametrize('n', [3, 8, 11])
def test_high_order_pressure_gradient_is_recovered_with_fixed_gauges(n, linear_solver):
    model = SolenoidalModel(Space(n, 3., 1.), .02, linear_solver=linear_solver)
    a, b = Legendre.basis(n), Legendre.basis(1)
    dx = model.project(lambda x, y: (2/3)*a.deriv()(2*x/3 - 1)*b(2*y-1))
    dy = model.project(lambda x, y: 2*a(2*x/3 - 1)*b.deriv()(2*y-1))
    rhs = np.concatenate((dx, dy))
    solution = model.solve(rhs, mass=1., viscosity=.02)
    expected = np.zeros((n+2,n+2))
    expected[n,1] = 1.
    np.testing.assert_allclose(solution.pressure.reshape(expected.shape), expected, atol=1e-12)
    np.testing.assert_allclose(solution.velocity, 0., atol=1e-12)
    np.testing.assert_allclose(model.apply_G(solution.pressure), rhs, atol=2e-11)
    assert solution.residual < 1e-12


def test_recovery_checks_all_momentum_rows_and_does_not_change_the_sav_step():
    space = Space(9, 1.3, .8)
    full = SolenoidalModel(space, .05)
    reduced = SolenoidalModel(space, .05, recover_pressure=False)
    rng = np.random.default_rng(27)
    load = rng.normal(size=2*full.modes)
    solution = full.solve(load, mass=.7, viscosity=.025)
    defect = .7*solution.velocity+.025*full.apply_K(solution.velocity)+full.apply_G(solution.pressure)-load
    np.testing.assert_allclose(defect, 0., atol=1e-11)
    p = solution.pressure.reshape(11,11)
    np.testing.assert_array_equal(p[8:10,8:10], 0.)
    np.testing.assert_array_equal(p[::10,::10], 0.)
    initial = full.state(0., solution.velocity, .1)
    full.force = reduced.force = lambda t: load
    scheme = SDIRK3MRSAV()
    a, b = (scheme.step(model, initial, .001) for model in (full, reduced))
    np.testing.assert_allclose(full.vector(a.state), reduced.vector(b.state), atol=1e-13)
    assert a.state.r == pytest.approx(b.state.r, abs=1e-14)
    for s, z in zip(a.stages, b.stages, strict=True):
        assert s.pressure.shape == (121,) and s.pressure[0] == 0.
        assert z.pressure.size == 0 and max(s.residual, z.residual) < 1e-11


def test_invalid_initial_field_and_incompatible_lift_are_rejected():
    space = Space(7)
    with pytest.raises(ValueError):
        SolenoidalModel(space, .05, linear_solver='unknown')
    model = SolenoidalModel(space, .05)
    with pytest.raises(ValueError, match='project_velocity'):
        model.state(0., np.ones(2*model.modes))
    initial = model.state(0., model.zero_velocity())
    initial.u[-1, 0] = 1.
    with pytest.raises(ValueError, match='project_velocity'):
        SDIRK3MRSAV().step(model, initial, .001)
    with pytest.raises(ValueError, match='SolenoidalLid'):
        SolenoidalModel(space, .05, lifting=SolenoidalLid(Space(6)))
    with pytest.raises(ValueError, match='SolenoidalLid'):
        # A dynamic caller could pass the weak model's horizontal-only lifting.
        SolenoidalModel(space, .05, lifting=LidLifting(space))  # type: ignore[arg-type]
