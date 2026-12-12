"""Cached sampling, separable mass solves and common-matrix Stokes columns."""
import numpy as np
import pytest

from solver.spectral.assembly import Space
from solver.spectral.model import SpectralModel
from solver.spectral.mass import TensorMass
from solver.spectral.lifting import LidLifting, regularised
from solver.spectral.stokes import SpectralStokes
from solver.spectral.quadrature import QuadratureCache
from solver.spectral import quadrature


def test_cached_rectangle_sampling_keeps_physical_coordinates_and_public_arrays(monkeypatch):
    space = Space(6, 1.3, .8)
    model = SpectralModel(space, .1)
    plan = model._quadrature.get(model.quadrature_extra)
    u = np.zeros((space.size, space.size))
    u[0, 0] = 1.
    x, y = np.meshgrid(plan.x, plan.y)
    # phi_0(x)=6*x/lx*(1-x/lx); this reference uses no basis recurrences.
    exact = 36*x/space.lx*(1-x/space.lx)*y/space.ly*(1-y/space.ly)
    np.testing.assert_allclose(plan.evaluate(u), exact, atol=2e-15)
    ux = 36/space.lx*(1-2*x/space.lx)*y/space.ly*(1-y/space.ly)
    np.testing.assert_allclose(plan.divergence(u, np.zeros_like(u)), ux, atol=1e-14)
    assert not plan.x.flags.writeable and not plan.values_x.flags.writeable
    public_x = space.nodes(extra=model.quadrature_extra)[0]
    public_x[:] = 0.
    assert np.all(plan.x > 0.)
    field = np.r_[u.ravel(), np.zeros(u.size)]
    expected = model.nonlinear(field)
    expected_diagnostic = model.diagnostics(model.state(0., field))

    def forbidden(*args, **kwargs):
        raise AssertionError('warm sampling rebuilt quadrature or bases')

    monkeypatch.setattr(Space, 'nodes', forbidden)
    monkeypatch.setattr(Space, 'velocity_values', forbidden)
    monkeypatch.setattr(Space, 'velocity_derivatives', forbidden)
    np.testing.assert_array_equal(model.nonlinear(field), expected)
    assert model.diagnostics(model.state(0., field)) == expected_diagnostic
    model.physical_divergence_inf(field)
    model.close()
    assert not model._quadrature.plans


@pytest.mark.parametrize('extra', [8, 9])
def test_modal_divergence_covers_every_node_and_highest_degrees(monkeypatch, extra):
    monkeypatch.setattr(quadrature, '_MODAL_DIVERGENCE_MIN_SIZE', 9)
    space = Space(9, 1.3, .8)
    plan = QuadratureCache(space).get(extra)
    rng = np.random.default_rng(12)
    u, v = rng.normal(size=(2, space.size, space.size))
    # Evaluate derivatives of the independent Legendre coefficient representation.
    from numpy.polynomial.legendre import legder, legval2d
    def plain(field):
        n = field.shape[0]
        out = np.zeros((n+2, n+2))
        out[:n, :n] = field
        out[2:, :n] -= field
        out[:n, 2:] -= field
        out[2:, 2:] += field
        return out
    x, y = np.meshgrid(2*plan.x/space.lx-1, 2*plan.y/space.ly-1)
    divergence = ((2/space.lx)*legval2d(x, y, legder(plain(u), axis=0))
                  + (2/space.ly)*legval2d(x, y, legder(plain(v), axis=1)))
    np.testing.assert_allclose(plan.divergence(u, v), divergence, rtol=1e-12, atol=3e-12)


def test_quadrature_cache_is_bounded_and_uses_recent_resolutions():
    cache = QuadratureCache(Space(4), capacity=2)
    first = cache.get(3)
    cache.get(4)
    assert cache.get(3) is first
    cache.get(5)
    assert list(cache.plans) == [3, 5]


@pytest.mark.parametrize('size', [1, 6, 32])
def test_tensor_mass_inverse_recovers_known_modal_coefficients_on_a_rectangle(size):
    from solver.spectral.assembly import velocity_mass
    space = Space(size, 1.3, .8)
    exact = np.random.default_rng(73).normal(size=size**2)
    mass = velocity_mass(space)
    recovered = TensorMass(space).solve(mass @ exact)
    np.testing.assert_allclose(recovered, exact, rtol=2e-12, atol=2e-12)
    assert np.linalg.norm(mass @ recovered-mass @ exact) < 1e-14


def test_large_tensor_mass_recovers_mixed_parities_with_small_backward_error():
    from solver.spectral.assembly import velocity_mass
    space = Space(129, 1.3, .8)
    exact = np.random.default_rng(73).normal(size=space.velocity_dofs)
    mass = velocity_mass(space)
    load = mass @ exact
    recovered = TensorMass(space).solve(load)
    # At this order the mass inverse amplifies roundoff in the assembled load.
    assert np.linalg.norm(recovered-exact) < 1e-11*np.linalg.norm(exact)
    assert np.linalg.norm(mass @ recovered-load) < 5e-15*np.linalg.norm(load)


def test_projected_polynomial_keeps_coefficients_instead_of_weak_loads():
    space = Space(6, 1.3, .8)
    model = SpectralModel(space, .1)
    def exact(x, y):
        return x*(space.lx-x)*y*(space.ly-y)*(.7+2*x-y+x*y)
    coefficients = model.project(exact)
    x, y = np.meshgrid(np.linspace(0., space.lx, 17), np.linspace(0., space.ly, 13))
    values = space.evaluate(coefficients.reshape(6, 6), x[0], y[:, 0])
    np.testing.assert_allclose(values, exact(x, y), atol=2e-15)


def test_batched_stokes_recovers_independent_known_columns_and_checks_each_column():
    solver = SpectralStokes(Space(6, 1.3, .8), tolerance=1e-12)
    random = np.random.default_rng(92)
    velocities = [random.normal(size=(2, 36))*scale for scale in (1., 1e-4)]
    pressures = [random.normal(size=36)*scale for scale in (1., 1e-4)]
    for pressure in pressures:
        pressure[0] = 0.
    h = 1.7*solver.mass+.013*solver.stiffness
    loads_x = [h @ w[0]-solver.divergence_x.T @ p for w, p in zip(velocities, pressures)]
    loads_y = [h @ w[1]-solver.divergence_y.T @ p for w, p in zip(velocities, pressures)]
    constraints = [solver.divergence_x @ w[0]+solver.divergence_y @ w[1] for w in velocities]
    results = solver.solve_columns(loads_x, loads_y, mass=1.7, viscosity=.013, continuities=constraints)
    assert solver.factorizations == 1 and solver.solve_calls == 1 and solver.right_hand_sides == 2
    for solution, velocity, pressure in zip(results, velocities, pressures):
        np.testing.assert_allclose(solution.velocity_x.ravel(), velocity[0], atol=3e-14)
        np.testing.assert_allclose(solution.velocity_y.ravel(), velocity[1], atol=3e-14)
        np.testing.assert_allclose(solution.pressure.ravel(), pressure, atol=3e-14)
    lu, matrix = solver.cache[1.7, .013]
    class CorruptSecondColumn:
        def solve(self, load):
            result = lu.solve(load)
            result[0, 1] += 1e-3
            return result
    solver.cache[1.7, .013] = (CorruptSecondColumn(), matrix)
    with pytest.raises(RuntimeError, match='Spectral Stokes residual'):
        solver.solve_columns(loads_x, loads_y, mass=1.7, viscosity=.013, continuities=constraints)


def test_batched_model_keeps_lifting_only_on_first_column():
    space = Space(6, 1.3, .8)
    model = SpectralModel(space, .1, lifting=LidLifting(space))
    columns = [np.random.default_rng(j).normal(size=72)*.01 for j in (3, 4)]
    batched = model.solve_columns(columns, mass=1., viscosity=.001)
    singles = [model.solve(column, mass=1., viscosity=.001, with_boundary_data=j == 0)
               for j, column in enumerate(columns)]
    for first, second in zip(batched, singles):
        np.testing.assert_allclose(first.velocity, second.velocity, atol=3e-14)
        np.testing.assert_allclose(first.pressure, second.pressure, atol=3e-14)
    combined = model.combine((1., batched[0].velocity), (-.3, batched[1].velocity))
    assert model.max_abs(model.apply_D(combined)) < 1e-13


@pytest.mark.parametrize('backend', ['direct', 'tensor'])
def test_response_divergence_uses_only_its_own_boundary_data(backend):
    space = Space(6, 1.3, .8)
    model = SpectralModel(space, .1, lifting=LidLifting(space, regularised), stokes_backend=backend)
    zero = model.zero_velocity()
    first, correction = model.solve_columns([zero, zero], mass=1., viscosity=.001)
    single = model.solve(zero, mass=1., viscosity=.001, with_boundary_data=False)

    # The lid drives the first field. A homogeneous zero load gives exactly zero correction.
    total = model.diagnostics(model.state(0., first.velocity))
    assert first.divergence_inf == pytest.approx(total['divergence_inf'], abs=1e-13)
    for response in (correction, single):
        np.testing.assert_array_equal(response.velocity, zero)
        assert response.divergence_inf == 0.


def test_factor_cache_reuses_exact_shifts_with_bounded_lru():
    solver = SpectralStokes(Space(4), cache_size=2)
    first = solver._system(1., .01)
    solver._system(1., .02)
    assert solver._system(1., .01) is first
    solver._system(1., .03)
    assert list(solver.cache) == [(1., .01), (1., .03)]
