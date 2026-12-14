"""Independent tensor quadrature and shifted solves for the magnetic curl basis."""
import numpy as np
import pytest
from numpy.polynomial.legendre import Legendre, leggauss

from solver.spectral.basis import Array
from solver.spectral.magnetic import MagneticSolver


def _quadrature(n: int, lx: float, ly: float) -> tuple[Array, Array]:
    """Sample the two field components and current of every potential basis function."""
    nodes, weights = leggauss(n+3)
    phi = [Legendre.basis(i) - Legendre.basis(i+2) for i in range(n)]
    f, df, ddf = [np.column_stack([p.deriv(order)(nodes) for p in phi]) for order in range(3)]
    bx = np.kron(f, (2/ly)*df)
    by = -np.kron((2/lx)*df, f)
    current = -np.kron((2/lx)**2*ddf, f) - np.kron(f, (2/ly)**2*ddf)
    w = np.kron(weights, weights)[:, None]*(lx*ly/4)
    return bx.T @ (w*bx) + by.T @ (w*by), current.T @ (w*current)


@pytest.mark.parametrize('n', [1, 2, 5, 8])
def test_shifted_columns_match_field_and_current_quadrature(n: int) -> None:
    # One mode omits odd parity, five gives unequal even and odd block sizes.
    lx, ly = 2.5, .8
    solver = MagneticSolver(n, lx, ly)
    m, k = _quadrature(n, lx, ly)
    rhs = np.random.default_rng(n).normal(size=(n*n, 2))
    for apply, matrix in [(solver.apply_mass, m), (solver.apply_stiffness, k)]:
        np.testing.assert_allclose(apply(rhs), matrix @ rhs, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(apply(rhs[:, 0]), matrix @ rhs[:, 0], atol=1e-10, rtol=1e-12)
    for mass, viscosity in [(1., 0.), (0., 1.), (.7, .002)]:
        matrix = mass*m + viscosity*k
        a, residual = solver.solve_checked(rhs, mass, viscosity)
        np.testing.assert_allclose(a, np.linalg.solve(matrix, rhs), atol=1e-13, rtol=1e-11)
        np.testing.assert_allclose(matrix @ a, rhs, atol=2e-12, rtol=0.)
        assert residual.shape == (2,) and np.max(residual) < 1e-13


def test_high_modes_and_disparate_load_scales() -> None:
    n = 128
    solver = MagneticSolver(n, 1.5, .8)
    rhs = np.random.default_rng(37).normal(size=(n*n, 2)) * [1e5, 1.]
    a, residual = solver.solve_checked(rhs, 0., 1.)
    error = np.max(abs(solver.apply_stiffness(a)-rhs), axis=0)
    np.testing.assert_allclose(residual, error/(1+np.max(abs(rhs), axis=0)))
    assert np.max(residual) < 2e-12


def test_larger_load_cannot_mask_corruption_of_the_other_parity() -> None:
    solver = MagneticSolver(3, 1.5, .8)
    rhs = np.zeros((9, 2))
    rhs[0, 0], rhs[3, 1] = 1e8, 1.
    solver.solve(rhs, 1., 0.)
    # Only the second column uses odd x modes. Keep the original shift factors.
    solver.x.s[1, 1] *= 1.001
    with pytest.raises(RuntimeError, match='column 1'):
        solver.solve(rhs, 1., 0.)


def test_only_the_last_exact_shift_is_reused() -> None:
    solver = MagneticSolver(5, 1., 2.)
    a, residual = solver.solve_checked(np.empty((25, 0)), 1., .1)
    assert a.shape == (25, 0) and residual.shape == (0,)
    assert (solver.factorizations, solver.solves) == (0, 0)
    for shift in (.1, .1, np.nextafter(.1, 1.), .1):
        solver.solve(np.ones((25, 2)), 1., shift)
    assert (solver.factorizations, solver.solves) == (3, 8)
    solver.clear()
    solver.solve(np.ones((25, 2)), 1., .1)
    assert (solver.factorizations, solver.solves) == (4, 10)


def test_invalid_sizes_shifts_and_loads() -> None:
    for n, lx, ly in [(0, 1., 1.), (True, 1., 1.), (4, 0., 1.), (4, 1., np.inf)]:
        with pytest.raises(ValueError):
            MagneticSolver(n, lx, ly)
    with pytest.raises(ValueError):
        MagneticSolver(4, 1., 1., tolerance=np.nan)
    solver = MagneticSolver(4, 1., 1.)
    for mass, viscosity in [(0., 0.), (-1., 2.), (1., -1.), (np.nan, 1.), (1., np.inf)]:
        with pytest.raises(ValueError):
            solver.solve(np.zeros((16, 1)), mass, viscosity)
    for rhs in [np.zeros(16), np.zeros((15, 1)), np.full((16, 1), np.nan), np.ones((16, 1), complex)]:
        with pytest.raises(ValueError):
            solver.solve(rhs, 1., 1.)
    for apply in (solver.apply_mass, solver.apply_stiffness):
        with pytest.raises(ValueError):
            apply(np.zeros((4, 4)))
    assert (solver.factorizations, solver.solves) == (0, 0)
