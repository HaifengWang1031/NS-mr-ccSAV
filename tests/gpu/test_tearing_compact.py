"""Compare compact CUDA steps against independent dense CPU transforms."""
import numpy as np
import pytest

from solver.fourier_legendre import TearingModel, TearingParameters
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


@pytest.mark.parametrize('graph', [False, True], ids=['eager', 'graph'])
def test_compact_cuda_replay_preserves_both_fields_and_embedded_states(graph: bool) -> None:
    cp = pytest.importorskip('cupy')
    pytest.importorskip('nvmath')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('No visible CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    from solver.fourier_legendre.cuda import CudaFourierLegendreMHD

    space = TearingParameters().space(4, 128)
    dense = TearingModel(space)
    gpu = CudaFourierLegendreMHD(TearingModel(space, compact=True), graph=graph)
    try:
        q0 = dense.vector(dense.initial())
        np.testing.assert_allclose(gpu.vector(gpu.initial()).get(), q0, atol=2.e-12, rtol=0.)
        q = q0+1.e-4*np.random.default_rng(324).normal(size=dense.size)
        host, device = dense.state(0., q), gpu.state(0., q)
        scheme = SDIRK3MRSAV(gamma=1000.)
        saved = []
        for dt in (.00625, .0016, .00625):
            reference = scheme.step(dense, host, dt)
            trial = scheme.step(gpu, device, dt)
            host, device = reference.state, trial.state
            saved.append((reference, trial))

        # Reading earlier results here catches graph buffers reused across steps.
        for reference, trial in saved:
            assert trial.state.t == reference.state.t
            assert abs(trial.state.r-reference.state.r) < 2.e-12
            np.testing.assert_allclose(gpu.vector(trial.state).get(), dense.vector(reference.state),
                                       atol=2.e-12, rtol=0.)
            np.testing.assert_allclose(trial.embedded_velocity.get(), reference.embedded_velocity,
                                       atol=2.e-12, rtol=0.)
            stats, expected = gpu.diagnostics(trial.state), dense.diagnostics(reference.state)
            assert stats['divergence_inf'] < 1.e-10 and stats['magnetic_divergence_inf'] < 1.e-10
            for key in ('kinetic_energy_integral', 'ohmic_dissipation_integral', 'core_normal_rms'):
                np.testing.assert_allclose(stats[key], expected[key], atol=2.e-12, rtol=0., err_msg=key)
    finally:
        gpu.close()
