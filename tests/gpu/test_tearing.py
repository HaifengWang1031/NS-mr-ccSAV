"""Tearing in physical units through the resident Fourier–Legendre backend."""
import numpy as np
import pytest

from solver.adaptivity import IController, ScalarAmplitudeControl, integrate_adaptive
from solver.fourier_legendre import ChannelSpace
from solver.fourier_legendre.tearing import TearingModel
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


@pytest.fixture(params=[False, True], ids=['eager', 'graph'])
def gpu(request):
    cp = pytest.importorskip('cupy')
    pytest.importorskip('nvmath')
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not count:
        pytest.skip('No visible CUDA device')
    from solver.fourier_legendre.cuda import CudaFourierLegendreMHD

    cpu = TearingModel(ChannelSpace(6, 24, 2.4))
    model = CudaFourierLegendreMHD(cpu, graph=request.param)
    request.addfinalizer(model.close)
    return model


def test_tearing_upload_physical_fields_and_unequal_embedded_steps(gpu) -> None:
    cpu = gpu.cpu
    host = cpu.initial()
    original = cpu.vector(host).copy()
    velocity, magnetic = original.reshape(cpu.space.shape)
    assert not velocity.any() and np.linalg.norm(magnetic) > 1.
    start = resident = gpu.upload_state(host)
    np.testing.assert_array_equal(gpu.vector(start).get(), original)
    np.testing.assert_array_equal(gpu.vector(gpu.initial()).get(), original)
    scheme = SDIRK3MRSAV(gamma=1000.)
    saved = []
    for dt in (.01, .035, .01, .035):
        expected = scheme.step(cpu, host, dt)
        actual = scheme.step(gpu, resident, dt)
        saved.append((expected, actual))
        host, resident = expected.state, actual.state

    # Read after further graph replays so a reused output buffer is visible.
    np.testing.assert_array_equal(gpu.vector(start).get(), original)
    x = .03+np.arange(19)*(2*np.pi/.6)/19
    y = np.linspace(-4., 4., 41)
    for expected, actual in saved:
        recovered = gpu.download_state(actual.state)
        assert recovered.t == expected.state.t
        assert recovered.r == pytest.approx(expected.state.r, abs=2.e-12, rel=0.)
        np.testing.assert_allclose(cpu.vector(recovered), cpu.vector(expected.state),
                                   atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(actual.embedded_velocity.get(), expected.embedded_velocity,
                                   atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(cpu.flux(recovered, x, y), cpu.flux(expected.state, x, y),
                                   atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(cpu.physical_fields(recovered, x, y),
                                   cpu.physical_fields(expected.state, x, y), atol=2.e-10, rtol=0.)
        stats = gpu.diagnostics(actual.state)
        reference = cpu.diagnostics(expected.state)
        for key in ('kinetic_energy_integral', 'magnetic_energy_integral', 'ohmic_dissipation_integral'):
            assert stats[key] == pytest.approx(reference[key], abs=2.e-12, rel=2.e-12)
        assert max(stats['divergence_inf'], stats['magnetic_divergence_inf']) < 1.e-10
    assert gpu.diagnostics(resident)['kinetic_energy_integral'] > 0.


def test_tearing_rejection_preserves_state_and_only_acceptances_update_history(gpu) -> None:
    cpu = gpu.cpu
    host = cpu.initial()
    start = gpu.upload_state(host)
    scheme = SDIRK3MRSAV(gamma=1000.)
    # Set a deliberately tight test tolerance from the CPU embedded pair.
    # The proposed whole interval should fail by a factor of about eight.
    end = .2
    trial = scheme.step(cpu, host, end)
    defect = np.linalg.norm(cpu.vector(trial.state)-trial.embedded_velocity)
    assert defect > 1.e-13
    accepted = []
    run = integrate_adaptive(
        gpu, scheme, start, end, end, controller=IController(atol=defect/8, rtol=0., max_steps=32),
        scalar_control=ScalarAmplitudeControl(atol=1.e-4), on_accept=accepted.append)
    assert run.status == 'complete', run.error
    assert run.final.t == end
    assert run.attempts[0]['reason'] == 'error_exceeded' and run.attempts[0]['error_u'] > 1.
    assert not run.attempts[0]['accepted']
    assert start.t == start.r == float(start.scalar) == 0.
    np.testing.assert_array_equal(gpu.vector(start).get(), cpu.vector(host))
    assert len(accepted) == run.accepted_steps < run.attempted_steps

    # Replay accepted steps only. No rejected candidate may seed a retry or
    # change the previous accepted errors used for the continuation.
    previous = None
    index = 0
    for attempt in run.attempts:
        assert attempt['t'] == pytest.approx(host.t, abs=1.e-14, rel=0.)
        for suffix in ('', '_u', '_r'):
            recorded = attempt['previous_accepted_error'+suffix]
            if previous is None:
                assert np.isnan(recorded)
            else:
                assert recorded == previous['error'+suffix]
        if attempt['accepted']:
            host = scheme.step(cpu, host, attempt['step']).state
            node = accepted[index]
            np.testing.assert_allclose(gpu.vector(node).get(), cpu.vector(host), atol=2.e-12, rtol=0.)
            assert node.r == pytest.approx(host.r, abs=2.e-12, rel=0.)
            previous = attempt
            index += 1
    history = run.continuation
    assert history is not None and previous is not None
    assert history.accepted_steps == index == run.accepted_steps
    assert history.attempted_steps == len(run.attempts)
    assert history.previous_u == previous['error_u'] and history.previous_r == previous['error_r']
