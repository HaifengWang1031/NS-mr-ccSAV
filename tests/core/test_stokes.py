import numpy as np
import pytest
from solver.channel import ChannelGrid, ChannelModel
from solver.mac_ns import MACNavierStokes
from solver.mac.grid import MACGrid
from solver.mac.operators import MACOperators
from solver.mac.stokes import DirectStokes, StokesResult
from solver.mac.tensor_stokes import TensorStokes
from solver.mac.wall_stokes import WallReducedStokes

def test_pressure_gradient_produces_zero_velocity_on_rectangular_grid():
    grid = MACGrid(7, 5, lx=2.0, ly=1.0)
    ops = MACOperators(grid)
    p = np.arange(grid.np, dtype=float)**2
    p -= p.mean()
    backend = DirectStokes(ops, cache_size=2)
    result = backend.solve(ops.G @ p, mass=1.0, viscosity=0.07)
    assert np.max(np.abs(result.velocity)) < 1e-10
    np.testing.assert_allclose(result.pressure.ravel(), p, atol=1e-9)
    assert result.divergence_inf < 1e-10
    assert result.residual < 1e-10
    assert abs(result.pressure.mean()) < 1e-12

def test_multi_rhs_and_bounded_factorization_cache():
    grid=MACGrid(7,5)
    ops=MACOperators(grid)
    solver=DirectStokes(ops,cache_size=2)
    rhs=np.random.default_rng(12).normal(size=(grid.size,2))
    both=solver.solve(rhs,mass=1.,viscosity=.1)
    for i in range(2):
        single=solver.solve(rhs[:,i],mass=1.,viscosity=.1)
        np.testing.assert_allclose(single.velocity,both.velocity[:,i],atol=1e-12)
    assert solver.factorizations==1
    solver.solve(rhs,mass=1.,viscosity=.2)
    solver.solve(rhs,mass=1.,viscosity=.3)
    assert len(solver.cache)==2
    solver.solve(rhs,mass=1.,viscosity=.1)
    assert solver.factorizations==4


@pytest.mark.parametrize('channel', [False, True])
def test_direct_model_reports_each_column_and_keeps_batch_norms(channel):
    model = (ChannelModel(ChannelGrid(7, 5), .1) if channel
             else MACNavierStokes(MACGrid(7, 5), .1))
    loads = np.random.default_rng(31).normal(size=(model.grid.size, 3)) * [0., 1., 100.]
    responses = model.solve_columns(loads.T, mass=0., viscosity=1.)
    batch = model.solve(loads, mass=0., viscosity=1.)
    assert len(responses) == loads.shape[1]
    assert model.backend.factorizations == 1

    defect = model.ops.K @ batch.velocity + model.ops.G @ batch.pressure.reshape(model.grid.np, 3) - loads
    divergence = model.ops.D @ batch.velocity
    assert batch.residual == np.max(np.abs(defect))/(1 + np.max(np.abs(loads)))
    assert batch.divergence_inf == np.max(np.abs(divergence))
    for k, response in enumerate(responses):
        residual = np.max(np.abs(defect[:, k]))/(1 + np.max(np.abs(loads[:, k])))
        assert response.residual == residual
        assert response.divergence_inf == np.max(np.abs(divergence[:, k]))


@pytest.mark.parametrize('backend_type', [TensorStokes, WallReducedStokes])
def test_matrix_free_checks_distinguish_zero_and_nonzero_columns(backend_type):
    grid = MACGrid(11, 7, 1.4, .8)
    model = MACNavierStokes(grid, .1, backend=backend_type(grid))
    rhs = np.random.default_rng(18).standard_normal(grid.size)
    columns = [rhs, np.zeros_like(rhs), 32*rhs]
    results = model.solve_columns(columns, mass=1., viscosity=.04)
    assert results[1].residual == results[1].divergence_inf == 0.
    for k in (0, 2):
        single = model.solve(columns[k], mass=1., viscosity=.04)
        np.testing.assert_allclose(results[k].velocity, single.velocity, atol=2e-12)
        divergence = model.physical_divergence_inf(results[k].velocity)
        assert results[k].divergence_inf == pytest.approx(divergence, abs=2e-14)
        assert results[k].residual == pytest.approx(single.residual, abs=2e-14)


def test_custom_backend_can_still_return_only_batch_diagnostics():
    grid = MACGrid(7, 5)
    calls = []

    class BatchOnly:
        def solve(self, rhs, *, mass, viscosity):
            calls.append(rhs.shape)
            return StokesResult(rhs, np.zeros((grid.ny, grid.nx, rhs.shape[1])), 1e-14, 2e-14)

    model = MACNavierStokes(grid, .1, backend=BatchOnly())
    responses = model.solve_columns([np.zeros(grid.size)] * 2, mass=1., viscosity=.1)
    assert calls == [(grid.size, 2)]
    assert [(r.residual, r.divergence_inf) for r in responses] == [(1e-14, 2e-14)] * 2


def test_tensor_stokes_matches_direct_for_rectangular_multi_rhs_and_limit_shifts():
    grid = MACGrid(7, 5, lx=2.0, ly=1.0)
    ops = MACOperators(grid)
    rhs = np.random.default_rng(19).normal(size=(grid.size, 2))
    tensor = TensorStokes(ops, tolerance=1e-10)
    for mass, viscosity in ((1.0, 0.07), (1.0, 0.0), (0.0, 0.07)):
        expected = DirectStokes(ops, tolerance=1e-10).solve(
            rhs, mass=mass, viscosity=viscosity
        )
        actual = tensor.solve(rhs, mass=mass, viscosity=viscosity)
        np.testing.assert_allclose(actual.velocity, expected.velocity, atol=3e-11)
        np.testing.assert_allclose(actual.pressure, expected.pressure, atol=3e-11)
        assert actual.residual < 1e-10
        assert actual.divergence_inf < 1e-10
        assert abs(actual.pressure.mean(axis=(0, 1))).max() < 1e-12


def test_tensor_stokes_reuses_setup_across_shifted_gradient_solves():
    grid = MACGrid(8, 6)
    ops = MACOperators(grid)
    rng = np.random.default_rng(23)
    pressure = rng.normal(size=grid.np)
    pressure -= pressure.mean()
    solver = TensorStokes(ops, tolerance=1e-10)
    setup_seconds = solver.setup_seconds
    for viscosity in (0.02, 0.05, 0.11):
        result = solver.solve(ops.G @ pressure, mass=1.0, viscosity=viscosity)
        np.testing.assert_allclose(result.velocity, 0.0, atol=2e-11)
        np.testing.assert_allclose(result.pressure.ravel(), pressure, atol=2e-10)
    assert solver.setup_seconds == setup_seconds
    assert solver.solves == 3
    assert solver.total_iterations > 0


def test_matrix_free_tensor_stokes_matches_sparse_operator_path():
    grid = MACGrid(11, 7, lx=2.0, ly=1.0)
    ops = MACOperators(grid)
    rhs = np.random.default_rng(37).normal(size=(grid.size, 2))
    matrix_free = TensorStokes(
        ops, tolerance=1e-10, matrix_free_operators=True
    )
    sparse = TensorStokes(ops, tolerance=1e-10, matrix_free_operators=False)

    for mass, viscosity in ((1.0, 0.03), (0.7, 0.09), (0.0, 0.05)):
        actual = matrix_free.solve(rhs, mass=mass, viscosity=viscosity)
        expected = sparse.solve(rhs, mass=mass, viscosity=viscosity)
        np.testing.assert_allclose(actual.velocity, expected.velocity, atol=2e-11)
        np.testing.assert_allclose(actual.pressure, expected.pressure, atol=2e-11)
        assert matrix_free.last_iterations == sparse.last_iterations
        assert actual.residual < 1e-10
        assert actual.divergence_inf < 1e-10


def test_reused_transform_buffers_preserve_rhs_and_solution():
    grid = MACGrid(11, 7, lx=2.0, ly=1.0)
    ops = MACOperators(grid)
    rhs = np.random.default_rng(43).normal(size=(grid.size, 2))
    original = rhs.copy()
    reused = TensorStokes(
        ops,
        tolerance=1e-10,
        matrix_free_operators=True,
        reuse_transform_buffers=True,
    )
    baseline = TensorStokes(
        ops,
        tolerance=1e-10,
        matrix_free_operators=True,
        reuse_transform_buffers=False,
    )

    actual = reused.solve(rhs, mass=1.0, viscosity=0.05)
    expected = baseline.solve(rhs, mass=1.0, viscosity=0.05)

    np.testing.assert_array_equal(rhs, original)
    np.testing.assert_allclose(actual.velocity, expected.velocity, atol=2e-11)
    np.testing.assert_allclose(actual.pressure, expected.pressure, atol=2e-11)
    assert reused.last_iterations == baseline.last_iterations


def test_wall_preconditioners_reduce_shifted_iterations_without_changing_mac_solution() -> None:
    grid = MACGrid(31, 23, 1.4, .8)
    sparse = MACOperators(grid)
    reference = DirectStokes(sparse)
    baseline = TensorStokes(grid, krylov_tolerance=1e-13, fft_workers=1)
    wall = TensorStokes(grid, krylov_tolerance=1e-13, preconditioner="wall_pair", fft_workers=2)
    cross = TensorStokes(grid, krylov_tolerance=1e-13, preconditioner="wall_cross", fft_workers=2)
    rhs = np.random.default_rng(38).standard_normal((grid.size, 2))
    for mass, viscosity in ((1., .001), (1., .01), (1., .01), (0., .1), (1., 0.)):
        expected = reference.solve(rhs, mass=mass, viscosity=viscosity)
        baseline.solve(rhs, mass=mass, viscosity=viscosity)
        for backend in (wall, cross):
            actual = backend.solve(rhs, mass=mass, viscosity=viscosity)
            np.testing.assert_allclose(actual.velocity, expected.velocity, rtol=0, atol=2e-11)
            np.testing.assert_allclose(actual.pressure, expected.pressure, rtol=0, atol=2e-11)
            assert np.max(np.abs(sparse.D @ actual.velocity)) < 1e-10
        if mass == 1. and viscosity > 0:
            assert sum(wall.last_iterations) < sum(baseline.last_iterations)
            assert sum(cross.last_iterations) < sum(wall.last_iterations)


@pytest.mark.parametrize(('parity', 'parallel_recovery'), [(False, False), (True, False), (True, True)])
def test_wall_reduced_matches_direct_across_rectangular_shift_changes(
    parity: bool, parallel_recovery: bool,
) -> None:
    grid = MACGrid(13, 9, 1.4, .8)
    ops = MACOperators(grid)
    direct = DirectStokes(ops)
    wall = WallReducedStokes(grid, fft_workers=2, parity=parity, parallel_recovery=parallel_recovery)
    source = np.random.default_rng(41).standard_normal((grid.size, 3))
    rhs = source[:, ::2]
    original = rhs.copy()
    for mass, viscosity in ((1., .003), (0., .1), (1., 0.), (1., .003)):
        for force in (rhs, rhs[:, 1]):
            expected = direct.solve(force, mass=mass, viscosity=viscosity)
            actual = wall.solve(force, mass=mass, viscosity=viscosity)
            np.testing.assert_allclose(actual.velocity, expected.velocity, rtol=0, atol=2e-11)
            np.testing.assert_allclose(actual.pressure, expected.pressure, rtol=0, atol=2e-11)
            np.testing.assert_allclose(ops.D @ actual.velocity, 0., rtol=0, atol=1e-10)
    np.testing.assert_array_equal(rhs, original)
