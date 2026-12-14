import numpy as np
import pytest

from solver.fourier import FourierModel, FourierSpace
from solver.fourier.stokes import FourierStokes


@pytest.mark.parametrize('mass,viscosity', [(1., .03), (0., .7), (2., 0.)])
def test_known_shifted_solution_pressure_full_equation_and_batch(mass, viscosity):
    s = FourierSpace(21, 18, 3., 4.)
    x, y = 2*np.pi*s.x/s.lx, 2*np.pi*s.y/s.ly
    exact = s.velocity((2*np.pi/s.ly)*np.sin(x)*np.cos(y),
                       -(2*np.pi/s.lx)*np.cos(x)*np.sin(y))
    p = s.to_spectral(.3*np.cos(2*x)*np.sin(y))
    rhs = mass*exact+viscosity*s.k2*exact+s.gradient(p)
    before = rhs.copy()
    backend = FourierStokes(s)
    results = backend.solve_columns([rhs, 2*rhs], mass=mass, viscosity=viscosity)
    coordinates = backend.solve_coordinates([rhs, 2*rhs], mass=mass, viscosity=viscosity)
    np.testing.assert_array_equal(rhs, before)
    for factor, result, packed in zip((1., 2.), results, coordinates, strict=True):
        np.testing.assert_allclose(result.velocity, factor*exact, atol=2e-14)
        np.testing.assert_allclose(result.pressure, factor*p, atol=2e-14)
        assert result.residual < 1e-14 and result.divergence_inf < 2e-14
        assert result.pressure[0, 0] == 0
        assert packed.velocity.shape == (1, *s.spectral_shape)
        full = backend.basis.expand(packed.velocity)
        np.testing.assert_allclose(full, factor*exact, rtol=0., atol=2e-14)
        np.testing.assert_allclose(packed.pressure, factor*p, rtol=0., atol=2e-14)
        assert packed.pressure[0, 0] == 0
        if mass == 0:
            assert packed.velocity[0, 0, 0] == 0
        defect = (mass+viscosity*s.k2)*full+s.gradient(packed.pressure)-factor*rhs
        relative = np.max(np.abs(defect))/(1+factor*np.max(np.abs(rhs)))
        assert relative < 1e-14 and packed.residual == pytest.approx(relative, abs=5e-16)
        assert packed.divergence_inf < 2e-14
    beta = s.inner(rhs, results[0].velocity)
    assert beta >= 0
    assert beta == pytest.approx(s.inner(mass*exact+viscosity*s.k2*exact, exact), abs=1e-12)


def test_gradient_and_mean_modes():
    s = FourierSpace(16, 13)
    backend = FourierStokes(s)
    p = s.to_spectral(np.cos(s.x)*np.sin(s.y))
    solved = backend.solve(s.gradient(p), mass=1., viscosity=.2)
    np.testing.assert_allclose(solved.velocity, 0, atol=1e-14)
    np.testing.assert_allclose(solved.pressure, p, atol=1e-14)
    rhs = s.velocity(np.full(s.shape, 2.), np.full(s.shape, -3.))
    solved = backend.solve(rhs, mass=2., viscosity=1.)
    np.testing.assert_allclose(s.to_physical(solved.velocity),
                               np.stack([np.ones(s.shape), np.full(s.shape, -1.5)]), atol=1e-14)
    with pytest.raises(ValueError, match='zero-mean'):
        backend.solve(rhs, mass=0., viscosity=1.)


def test_steady_compatibility_is_checked_per_column_even_after_a_large_load():
    s = FourierSpace(16, 13)
    backend = FourierStokes(s)
    first = np.zeros((2, *s.spectral_shape), complex)
    first[1, 0, 1] = 1e8
    second = np.zeros_like(first)
    second[1, 0, 0] = 1e-7
    for solve in (backend.solve_columns, backend.solve_coordinates):
        with pytest.raises(ValueError, match='zero-mean'):
            solve([first, second], mass=0., viscosity=1.)


def test_pressure_gradient_is_part_of_the_full_stage_residual():
    s = FourierSpace(19, 16, lx=np.pi)
    model = FourierModel(s, .1)
    momentum = model.stage_momentum()
    # u=(.3,-.2)+(-3,2)sin(2x+3y), p=cos(4x-y).
    wave = np.sin(2*s.x+3*s.y)
    grad = np.sin(4*s.x-s.y)
    shift = .3
    scale = 1+13*shift
    rhs = s.to_spectral(np.stack([.3-3*scale*wave-4*grad, -.2+2*scale*wave+grad]))
    solved = momentum.solve(rhs, mass=1., viscosity=shift)
    assert solved.velocity[0, 0, 0] == pytest.approx(.3-.2j)
    for factor in (1., 0.):
        _, residual = momentum.stage_linear_residual(
            solved.velocity, factor*solved.pressure, rhs, np.zeros_like(rhs),
            shift=shift, dt=1., response=0., keep_linear=False)
        expected = (1-factor)*2/(1+np.max(np.abs(rhs)))
        assert residual == pytest.approx(expected, abs=1e-14)
