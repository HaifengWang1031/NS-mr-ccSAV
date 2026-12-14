"""Exact polynomial constraints and manufactured no-slip Stokes solutions."""
import numpy as np
import pytest
from numpy.polynomial import Legendre, Polynomial
from scipy import sparse as sp

from solver.spectral.assembly import Space, divergence_blocks
from solver.spectral.solenoidal import SolenoidalStokes, curl_basis, full_divergence


def test_curl_spans_the_full_kernel_including_modes_beyond_pressure():
    n = 7
    space = Space(n, 3., .8)
    z, d = curl_basis(space), full_divergence(space)
    assert sp.isspmatrix_csr(z) and sp.isspmatrix_csr(d)
    assert z.shape == (2*n*n, (n-2)**2) and z.nnz == 4*(n-2)**2
    assert d.shape == ((n+2)**2, 2*n*n)
    assert np.linalg.matrix_rank(z.toarray()) == z.shape[1] == 2*n*n - np.linalg.matrix_rank(d.toarray())
    np.testing.assert_allclose((d @ z).toarray(), 0., atol=2e-14)

    # The pressure test modes end at degree n-1 and miss this entire divergence.
    u = np.zeros(2*n*n)
    u[n*n-1] = 1.
    dx, _ = divergence_blocks(space)
    np.testing.assert_array_equal(dx @ u[:n*n], 0.)
    expected = np.zeros((n+2, n+2))
    expected[n, n-1] = -(2*n+1)*2/space.lx
    expected[n, n+1] = -expected[n, n-1]
    np.testing.assert_allclose(d @ u, expected.ravel(), atol=2e-14, rtol=0)


@pytest.mark.parametrize('linear_solver,n', [('direct', 8), ('woodbury', 9)])
@pytest.mark.parametrize('mass,viscosity', [(1., .01), (0., .2), (1., 0.)])
def test_rectangular_manufactured_solution_with_unresolved_gradient(mass, viscosity, linear_solver, n):
    space = Space(n, 3., .8)
    solver = SolenoidalStokes(space, linear_solver=linear_solver)
    # curl of (1-xi^2)^2 (1-eta^2)^2 (1+eta/2) on the reference square.
    f = Polynomial([1., 0., -2., 0., 1.])
    g = f*Polynomial([1., .5])

    def fields(x, y):
        ax = [f.deriv(k)(2*x/space.lx-1)*(2/space.lx)**k for k in range(4)]
        by = [g.deriv(k)(2*y/space.ly-1)*(2/space.ly)**k for k in range(4)]
        return (ax[0]*by[1], -ax[1]*by[0],
                ax[2]*by[1]+ax[0]*by[3], -ax[3]*by[0]-ax[1]*by[2])

    xq, _, yq, _ = space.nodes()
    xx, yy = np.meshgrid(xq, yq)
    u, v, lap_u, lap_v = fields(xx, yy)
    fx, fy = space.project(mass*u-viscosity*lap_u), space.project(mass*v-viscosity*lap_v)
    # The pressure P_n is one degree outside the mixed pressure space.
    grad = Legendre.basis(space.size).deriv()(2*xx/space.lx-1)*(2/space.lx)
    gradient = np.r_[space.project(grad).ravel(), np.zeros(space.velocity_dofs)]
    loads = np.column_stack([np.r_[fx.ravel(), fy.ravel()] + gradient, gradient])
    velocity, defect, residual = solver.solve_checked(loads, mass=mass, viscosity=viscosity)
    assert velocity.shape == defect.shape == loads.shape
    assert residual.shape == (2,) and np.max(residual) < 2e-12
    np.testing.assert_allclose(defect, -np.column_stack([gradient, gradient]), atol=2e-12, rtol=0)
    np.testing.assert_allclose(velocity[:, 1], 0., atol=2e-12)
    np.testing.assert_allclose(solver.D @ velocity, 0., atol=2e-12)

    x, y = np.linspace(0., space.lx, 31), np.linspace(0., space.ly, 23)
    exact_u, exact_v, _, _ = fields(*np.meshgrid(x, y))
    ux, uy = velocity[:, 0].reshape(2, space.size, space.size)
    np.testing.assert_allclose(space.evaluate(ux, x, y), exact_u, atol=2e-12, rtol=0)
    np.testing.assert_allclose(space.evaluate(uy, x, y), exact_v, atol=2e-12, rtol=0)


@pytest.mark.parametrize('corrupt', ['mass', 'divergence'])
def test_large_first_column_cannot_hide_a_defect_in_the_second(corrupt):
    solver = SolenoidalStokes(Space(4))
    # These two curls have disjoint parities. Only the small column touches
    # the (0, 2) mode. Perturb its operator after caching the correct factor.
    exact = solver.Z[:, :2].toarray()*[1.e8, 1.]
    loads = sp.block_diag([solver.mass, solver.mass]) @ exact
    actual = solver.solve_loads(loads, mass=1., viscosity=0.)
    np.testing.assert_allclose(actual, exact, atol=2e-14, rtol=2e-14)
    if corrupt == 'mass':
        solver.mass[2, 2] += 1.e-6
    else:
        # Alter just the coefficient of L_1(x) L_4(y), above the pressure cutoff.
        solver.D[1*(solver.space.size+2)+4, 2] += 1.e-6
    with pytest.raises(RuntimeError, match='column 1'):
        solver.solve_loads(loads, mass=1., viscosity=0.)


def test_strided_loads_preserve_independent_full_and_projected_defects():
    n = 11
    solver = SolenoidalStokes(Space(n, 1.3, .9), linear_solver='woodbury')
    loads = np.random.default_rng(42).normal(size=(2*n*n, 6))[:, ::-2]
    loads.setflags(write=False)
    velocity, defect, residual = solver.solve_checked(loads, mass=.8, viscosity=.04)

    # Assemble both velocity components independently of the packed batch layout.
    block = .8*solver.mass + .04*solver.stiffness
    expected = sp.block_diag([block, block]) @ velocity - loads
    np.testing.assert_allclose(defect, expected, atol=1e-14, rtol=0.)
    projected = np.max(np.abs(solver.Z.T @ defect), axis=0)
    scale = 1 + np.max(np.abs(solver.Z.T @ loads), axis=0)
    np.testing.assert_allclose(residual, projected/scale, atol=1e-15, rtol=0.)


def test_bounded_exact_shift_cache_and_empty_batch():
    solver = SolenoidalStokes(Space(3), cache_size=2)
    empty = solver.solve_checked(np.empty((18, 0)), mass=1., viscosity=0.)
    assert [a.shape for a in empty] == [(18, 0), (18, 0), (0,)] and not solver.cache
    load = np.zeros((18, 1))
    solver.solve_loads(load, mass=1., viscosity=.1)
    first = solver.cache[1., .1]
    for nu in [.2, .1, np.nextafter(.1, 1.)]:
        solver.solve_loads(load, mass=1., viscosity=nu)
    assert len(solver.cache) == 2 and (1., .2) not in solver.cache
    assert solver.cache[1., .1] is first


@pytest.mark.parametrize('n', [3, 4, 11])
def test_woodbury_reuses_only_the_last_exact_shift_for_a_batch(n):
    space = Space(n, 1.5, .75)
    direct = SolenoidalStokes(space)
    solver = SolenoidalStokes(space, linear_solver='woodbury')
    assert direct.woodbury is None and solver.woodbury is not None
    rng = np.random.default_rng(83)
    for shift in (.01, .01, np.nextafter(.01, 1.), .01):
        loads = rng.normal(size=(2*n*n, 3))
        expected = direct.solve_loads(loads, mass=1., viscosity=shift)
        actual = solver.solve_loads(loads, mass=1., viscosity=shift)
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0.)
        np.testing.assert_allclose(solver.D @ actual, 0., atol=2e-11)
    assert solver.woodbury.factorizations == 3
    assert solver.woodbury.solves == 8  # Each batch receives a solve and a defect correction.


def test_woodbury_counters_exclude_empty_batches_and_failed_factorizations(monkeypatch):
    from solver.spectral import solenoidal_woodbury

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError('singular boundary system')

    solver = SolenoidalStokes(Space(4), linear_solver='woodbury')
    reduced = solver.woodbury
    assert reduced is not None
    assert reduced.solve(np.empty((4, 0)), 1., .01).shape == (4, 0)
    loads = np.ones((32, 2))
    with monkeypatch.context() as m:
        m.setattr(solenoidal_woodbury, 'cho_factor', singular)
        with pytest.raises(np.linalg.LinAlgError, match='singular boundary'):
            solver.solve_loads(loads, mass=1., viscosity=.01)
    assert (solver.solves, solver.factorizations) == (0, 0)
    solver.solve_loads(loads, mass=1., viscosity=.01)
    solver.close()
    assert (solver.solves, solver.factorizations) == (2, 1)
    solver.solve_loads(loads, mass=1., viscosity=.01)
    assert (solver.solves, solver.factorizations) == (4, 2)


def test_invalid_space_controls_shifts_and_loads():
    for space in (Space(2), Space(4, lx=0.), Space(4, ly=np.inf)):
        with pytest.raises(ValueError):
            SolenoidalStokes(space)
    with pytest.raises(ValueError):
        SolenoidalStokes(Space(4), tolerance=np.nan)
    with pytest.raises(ValueError):
        SolenoidalStokes(Space(4), cache_size=0)
    with pytest.raises(ValueError):
        SolenoidalStokes(Space(4), linear_solver='unknown')
    solver = SolenoidalStokes(Space(4))
    for mass, viscosity in [(0., 0.), (-1., 2.), (1., -1.), (np.nan, 1.), (1., np.inf)]:
        with pytest.raises(ValueError):
            solver.solve_loads(np.zeros((32, 1)), mass=mass, viscosity=viscosity)
    for loads in [np.zeros(32), np.zeros((31, 1)), np.full((32, 1), np.nan), np.ones((32, 1), complex)]:
        with pytest.raises(ValueError):
            solver.solve_loads(loads, mass=1., viscosity=1.)
    assert not solver.cache
