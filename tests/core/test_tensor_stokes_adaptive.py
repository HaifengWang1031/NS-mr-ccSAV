"""Tensor/direct integration equivalence from explicit no-slip mathematical fields."""
import numpy as np
import pytest

from solver.adaptivity import IController, integrate_adaptive
from solver.integrate import Result, integrate
from solver.mac.grid import MACGrid
from solver.mac.operators import MACOperators
from solver.mac.tensor_stokes import TensorStokes
from solver.mac_ns import MACNavierStokes
from solver.schemes.sdirk2_mrsav import SDIRK2MRSAV
from solver.schemes.sdirk3 import SDIRK3
from tests.references.mac import forcing, initial_velocity


def test_tensor_backend_keeps_direct_rejections_steps_and_full_constraints() -> None:
    results = []
    for tensor in (False, True):
        grid = MACGrid(12, 10, 1.3, .8)
        model = MACNavierStokes(grid, .1)
        if tensor:
            model.backend = TensorStokes(model.ops, tolerance=1e-9, krylov_tolerance=1e-12)
        model.force = lambda t: forcing(grid, .1, .2, t)
        initial = model.state(0., initial_velocity(grid, .2))
        result = integrate_adaptive(model, SDIRK3(), initial, .002, .002,
                                    controller=IController(atol=1e-12, rtol=1e-8,
                                                           min_step=1e-7, max_step=.002))
        assert result.status == 'complete', result.error
        assert result.final.t == .002
        assert model.max_abs(model.apply_D(model.vector(result.final))) < 1e-11
        assert max(stage.continuity_residual for stage in result.final_stages) < 1e-11
        results.append((model, result))
    direct_model, direct = results[0]
    tensor_model, tensor = results[1]
    assert [a['accepted'] for a in direct.attempts] == [False, True, True]
    np.testing.assert_array_equal([a['accepted'] for a in tensor.attempts],
                                  [a['accepted'] for a in direct.attempts])
    np.testing.assert_allclose([a['step'] for a in tensor.attempts],
                               [a['step'] for a in direct.attempts], rtol=2e-8)
    np.testing.assert_allclose(tensor_model.vector(tensor.final),
                               direct_model.vector(direct.final), rtol=2e-11, atol=2e-11)


def test_wall_cross_tensor_mac_preserves_prescribed_sav_trajectory_and_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = MACGrid(14, 11, 1.3, .8)
    steps = [.0001, .0005, .0002]
    initial = initial_velocity(grid, .2)

    def run(backend: TensorStokes | None) -> Result:
        model = MACNavierStokes(grid, .1, force=lambda t: forcing(grid, .1, .2, t), backend=backend)
        result = integrate(model, SDIRK2MRSAV(), model.state(0., initial), steps,
                           snapshots=[steps[0], sum(steps)])
        assert result.status == 'complete', result.error
        assert result.times[-1] == sum(steps)
        assert max(row['divergence_inf'] for row in result.diagnostics) < 1e-10
        return result

    direct = run(None)

    def disallow_assembly(_: MACOperators) -> None:
        pytest.fail("The matrix-free MAC path accessed a sparse matrix")

    for matrix in ("K", "D", "G"):
        monkeypatch.setattr(MACOperators, matrix, property(disallow_assembly))
    optimized = run(TensorStokes(grid, preconditioner="wall_cross", fft_workers=2))
    np.testing.assert_array_equal(optimized.times, direct.times)
    for actual, expected in zip(optimized.snapshots, direct.snapshots, strict=True):
        np.testing.assert_allclose(actual.u, expected.u, rtol=0, atol=2e-11)
        np.testing.assert_allclose(actual.v, expected.v, rtol=0, atol=2e-11)
        np.testing.assert_allclose(actual.r, expected.r, rtol=0, atol=1e-12)
    np.testing.assert_allclose([r['dissipation'] for r in optimized.diagnostics],
                               [r['dissipation'] for r in direct.diagnostics], rtol=1e-10)
