"""Public CUDA MAC regressions against sparse direct and exact gradient loads."""
from importlib.util import find_spec

import numpy as np
import pytest

from solver.adaptivity import IController, ScalarErrorControl, integrate_adaptive
from solver.core import State
from solver.integrate import integrate
from solver.mac.grid import MACGrid
from solver.mac_ns import MACNavierStokes
from solver.schemes.sdirk3 import C
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from tests.references.mac import forcing, initial_velocity


@pytest.fixture(scope='module')
def cuda_mac():
    if find_spec('cupy') is None:
        pytest.skip('CuPy CUDA extra is not installed')
    if find_spec('solver_gpu') is None:
        pytest.skip('Optional solver_gpu package is not installed')
    import cupy as cp

    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        # CUDA runtime codes: insufficient driver and no visible CUDA device.
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if count == 0:
        pytest.skip('No visible CUDA device')

    from solver_gpu.mac import CudaMAC

    return CudaMAC


def assert_state_close(actual: State, expected: State) -> None:
    assert isinstance(actual, State)
    assert actual.t == expected.t
    assert actual.r == pytest.approx(expected.r, rel=0, abs=2e-10)
    for field, reference in ((actual.u, expected.u), (actual.v, expected.v)):
        assert isinstance(field, np.ndarray) and field.dtype == np.float64
        np.testing.assert_allclose(field, reference, rtol=0, atol=2e-10)


@pytest.mark.parametrize('fft_bytes', (None, 1024), ids=('whole-fft', 'slab-fft'))
def test_fixed_sav_matches_sparse_direct_on_rectangular_grid(cuda_mac, monkeypatch, fft_bytes):
    if fft_bytes is not None:
        from solver_gpu.mac import _transforms

        monkeypatch.setattr(_transforms, '_MAX_FFT_BYTES', fft_bytes)
    grid = MACGrid(14, 11, 1.3, .8)
    nu = .1
    load = forcing(grid, nu, .2, 0.)
    direct = MACNavierStokes(grid, nu, force=lambda _: load)
    model = cuda_mac(grid, nu, force=load, device=0)
    initial = direct.state(.125, initial_velocity(grid, .2), r=.04)
    resident = model.upload_state(initial)
    assert_state_close(model.download_state(resident), initial)

    steps = [.0005, .001, .002]
    expected = integrate(direct, SDIRK3MRSAV(gamma=8.), initial, steps)
    result = integrate(model, SDIRK3MRSAV(gamma=8.), resident, steps)
    assert expected.status == 'complete', expected.error
    assert result.status == 'complete', result.error
    assert result.times == expected.times
    final = model.download_state(result.final)
    assert_state_close(final, expected.final)

    # Check every cell, including the boundary cells and the dependent gauge row.
    divergence = np.diff(final.u, axis=1)/grid.hx + np.diff(final.v, axis=0)/grid.hy
    np.testing.assert_allclose(divergence, 0., rtol=0, atol=2e-10)
    assert result.diagnostics[-1]['divergence_inf'] == pytest.approx(
        np.max(np.abs(divergence)), rel=0, abs=2e-12,
    )
    for actual, reference in zip(result.diagnostics, expected.diagnostics, strict=True):
        assert actual == pytest.approx(reference, rel=2e-10, abs=2e-10)

    assert [len(row) for row in result.stages] == [4]*len(steps)
    for actual_row, reference_row in zip(result.stages, expected.stages, strict=True):
        for actual, reference in zip(actual_row, reference_row, strict=True):
            for name in ('residual', 'divergence_inf', 'continuity_residual', 'scalar_residual'):
                assert 0. <= actual[name] < 2e-10, (name, actual[name])
            assert actual['correction_count'] == 2
            np.testing.assert_allclose(actual['corrections'], reference['corrections'],
                                       rtol=0, atol=2e-10)

    assert len(result.final_stages) == 4
    for stage, reference in zip(result.final_stages, expected.final_stages, strict=True):
        pressure = model.download_stage_pressure(stage)
        assert isinstance(pressure, np.ndarray) and pressure.dtype == np.float64
        assert pressure.shape == (grid.ny, grid.nx)
        assert abs(pressure.mean()) < 1e-11
        np.testing.assert_allclose(pressure, reference.pressure, rtol=0, atol=2e-8)


def test_joint_i_rejection_preserves_velocity_and_sav_scalar(cuda_mac):
    grid = MACGrid(14, 11, 1.3, .8)
    direct = MACNavierStokes(grid, .1)
    model = cuda_mac(grid, .1)
    initial = direct.state(0., initial_velocity(grid, .2), r=.2)
    resident = model.upload_state(initial)

    # gamma*h=2 makes the discrete scalar decay visibly differ from exp(-gamma*h),
    # while the velocity estimator remains below tolerance on this small grid.
    gamma, first_step = 1000., .002
    controller = IController(atol=1e-5, rtol=1e-3, max_step=first_step, max_rejections=4)
    scalar_control = ScalarErrorControl(atol=1e-4, gamma=gamma)
    expected = integrate_adaptive(
        direct, SDIRK3MRSAV(gamma), initial, first_step, first_step,
        controller=controller, scalar_control=scalar_control, pause_requested=lambda: True,
    )
    result = integrate_adaptive(
        model, SDIRK3MRSAV(gamma), resident, first_step, first_step,
        controller=controller, scalar_control=scalar_control, pause_requested=lambda: True,
    )
    for run in (expected, result):
        assert run.status == 'paused', run.error
        assert run.accepted_steps == 1
        first, accepted = run.attempts[0], run.attempts[-1]
        assert first['reason'] == 'error_exceeded'
        assert first['error_u'] < 1 < first['error_r']
        assert all(not row['accepted'] and row['reason'] == 'error_exceeded'
                   for row in run.attempts[:-1])
        assert all(row['t'] == initial.t for row in run.attempts)
        assert accepted['accepted'] and accepted['error'] <= 1
        assert 0 < accepted['step'] < first_step

    np.testing.assert_allclose([row['step'] for row in result.attempts],
                               [row['step'] for row in expected.attempts], rtol=2e-6, atol=2e-11)
    for key in ('error_u', 'error_r'):
        np.testing.assert_allclose([row[key] for row in result.attempts],
                                   [row[key] for row in expected.attempts], rtol=2e-5, atol=2e-6)

    # Replay only the accepted step, at the CUDA controller's exact step size.
    # A rejected trial contaminating either the old field or old r cannot match it.
    replay = integrate(direct, SDIRK3MRSAV(gamma), initial, [float(result.attempts[-1]['step'])])
    assert replay.status == 'complete', replay.error
    assert_state_close(model.download_state(result.final), replay.final)
    unchanged = model.download_state(resident)
    assert unchanged.t == initial.t and unchanged.r == initial.r
    np.testing.assert_array_equal(unchanged.u, initial.u)
    np.testing.assert_array_equal(unchanged.v, initial.v)


def test_gradient_force_changes_pressure_but_not_velocity(cuda_mac):
    grid = MACGrid(9, 8, 1.3, .8)
    x, y = grid.coordinates('p')
    potential = (x + .2*y)**2 + np.sin(3*y - x)
    potential -= potential.mean()
    model_cpu = MACNavierStokes(grid, .1)
    load = model_cpu.apply_G(potential)
    initial = model_cpu.state(0., np.zeros(grid.size))
    model = cuda_mac(grid, .1, force=load)
    dt = .001
    result = integrate(model, SDIRK3MRSAV(), model.upload_state(initial), [dt])
    assert result.status == 'complete', result.error
    final = model.download_state(result.final)
    assert_state_close(final, model_cpu.state(dt, np.zeros(grid.size)))

    # With exactly zero stage velocities and convection, the original momentum
    # equation reduces to grad(p_i) = (c_i - c_{i-1}) f on every free face.
    for stage, weight in zip(result.final_stages, np.diff(C), strict=True):
        pressure = model.download_stage_pressure(stage)
        np.testing.assert_allclose(pressure, weight*potential, rtol=0, atol=2e-10)
        np.testing.assert_allclose(model_cpu.apply_G(pressure), weight*load, rtol=0, atol=2e-9)


def test_host_history_evicts_old_frames_and_keeps_latest_stage_pressures(cuda_mac):
    import cupy as cp

    from solver_gpu.mac import HostHistory

    grid = MACGrid(10, 9, 1.3, .8)
    load = forcing(grid, .1, .2, 0.)
    direct = MACNavierStokes(grid, .1, force=lambda _: load)
    model = cuda_mac(grid, .1, force=load)
    initial = direct.state(0., initial_velocity(grid, .2), r=.04)
    scheme = SDIRK3MRSAV(gamma=8.)
    step = 2.**-10
    controller = IController(atol=1e-5, rtol=1e-3, max_step=step)
    kept = HostHistory(model, every=2, capacity=2)
    with cp.cuda.Stream(non_blocking=True):
        result = integrate_adaptive(model, scheme, model.upload_state(initial), 6*step, step,
                                    controller=controller, on_advance=kept, retain_history=False)
    assert result.status == 'complete', result.error
    assert result.accepted_steps == result.attempted_steps == 6
    assert tuple(state.t for state in kept.snapshots) == (4*step, 6*step)
    for snapshot, count in zip(kept.snapshots, (4, 6), strict=True):
        reference = integrate(direct, scheme, initial, [step]*count)
        assert_state_close(snapshot, reference.final)
    for actual, expected in zip(result.final_stages, reference.final_stages, strict=True):
        assert isinstance(actual.pressure, np.ndarray)
        np.testing.assert_allclose(actual.pressure, expected.pressure, rtol=0, atol=2e-8)
