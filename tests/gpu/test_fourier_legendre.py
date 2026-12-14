"""Resident Fourier–Legendre channel MHD, with and without CUDA graph replay."""
from importlib.util import find_spec

import numpy as np
import pytest

from solver.fourier_legendre import ChannelSpace, FourierLegendreMHD
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


@pytest.fixture(scope='module')
def cuda_modules():
    for package in ('cupy', 'nvmath', 'solver_gpu'):
        if find_spec(package) is None:
            pytest.skip(f'Optional CUDA dependency {package} is not installed')
    import cupy as cp

    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not count:
        pytest.skip('No visible CUDA device')
    from solver_gpu.fourier_legendre import CudaFourierLegendreMHD

    return cp, CudaFourierLegendreMHD


@pytest.fixture
def cpu():
    return FourierLegendreMHD(ChannelSpace(5, 11, 1.3), epsilon=.005, beta=1.2, Q=.4)


@pytest.fixture(params=[False, True], ids=['eager', 'graph'])
def gpu(cuda_modules, cpu, request):
    _, create = cuda_modules
    model = create(cpu, graph=request.param)
    request.addfinalizer(model.close)
    return model


def test_shifted_columns_preserve_earlier_responses(cpu, gpu, cuda_modules):
    cp, _ = cuda_modules
    rng = np.random.default_rng(631)
    saved = []
    for shift in (.01, .003, .003, .01):
        columns = rng.normal(size=(2, cpu.size))
        columns[0] *= 1.e-6
        solutions = gpu.solve_columns([cp.asarray(f) for f in columns], mass=1., viscosity=shift)
        assert len(solutions) == 2
        saved.append((shift, columns, solutions))

    # Delay reads until all calls have reused any temporary buffers.
    for shift, rhs, solutions in saved:
        for f, solution in zip(rhs, solutions, strict=True):
            v = solution.velocity.get()
            np.testing.assert_allclose(v+shift*cpu.apply_K(v), f, rtol=2.e-12, atol=1.e-16)
            assert solution.pressure.size == 0
            assert 0. <= solution.residual < 1.e-10
            assert 0. <= solution.divergence_inf < 1.e-10
            assert max(cpu.stage_divergences(v)) < 1.e-10


def test_nonlinear_rejects_broadcast_into_graph_buffer(gpu):
    q = gpu.vector(gpu.initial())
    with pytest.raises(ValueError, match='packed channel vector'):
        gpu.nonlinear(q[:1])


def test_channel_graph_and_eager_batches_share_workspace_across_streams(cpu, cuda_modules, request):
    cp, create = cuda_modules
    gpu = create(cpu, graph=True)
    request.addfinalizer(gpu.close)
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    columns = 1.e-4*np.random.default_rng(479).normal(size=(3, cpu.size))
    inputs = cp.asarray(columns)
    ready = cp.cuda.get_current_stream().record()
    saved = []
    # Only the one- and two-column checks use graphs. Interpose an eager batch.
    for i, count in enumerate((1, 3, 2)):
        stream = streams[i % 2]
        stream.wait_event(ready)
        with stream:
            load = gpu.nonlinear(inputs[i])
            modal, physical = gpu.op.checks(inputs[:count])
            saved.append((load, modal, physical))
    gpu.close()  # Must wait for all workspace users, without destroying returned arrays.
    for i, (load, modal, physical) in enumerate(saved):
        np.testing.assert_allclose(load.get(), cpu.nonlinear(columns[i]), atol=1.e-12, rtol=1.e-11)
        assert modal.shape == physical.shape == ((1, 3, 2)[i], 2)
        assert float(modal.max()) < 1.e-10 and float(physical.max()) < 1.e-10


def test_unequal_steps_keep_both_fields_and_embedded_states(cpu, gpu):
    initial = 1.e-4*np.random.default_rng(942).normal(size=cpu.size)
    host = cpu.state(.25, initial, r=.01)
    original = resident = gpu.upload_state(host)
    load = gpu.nonlinear(gpu.vector(original))
    scheme = SDIRK3MRSAV(gamma=2.)
    saved = []
    for dt in (.001, .003, .002, .001):
        expected = scheme.step(cpu, host, dt)
        actual = scheme.step(gpu, resident, dt)
        saved.append((expected, actual))
        host, resident = expected.state, actual.state

    np.testing.assert_array_equal(gpu.vector(original).get(), initial)
    np.testing.assert_allclose(load.get(), cpu.nonlinear(initial), atol=1.e-12, rtol=1.e-11)
    for expected, actual in saved:
        host = gpu.download_state(actual.state)
        assert host.t == expected.state.t
        assert host.r == pytest.approx(expected.state.r, abs=2.e-12, rel=0.)
        np.testing.assert_allclose(cpu.vector(host), cpu.vector(expected.state), atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(actual.embedded_velocity.get(), expected.embedded_velocity,
                                   atol=2.e-12, rtol=0.)
        diagnostic = gpu.diagnostics(actual.state)
        for name, value in cpu.diagnostics(expected.state).items():
            assert diagnostic[name] == pytest.approx(value, abs=2.e-11, rel=2.e-11)
        assert len(actual.stages) == 4
        for a, b in zip(expected.stages, actual.stages, strict=True):
            assert b.pressure.size == 0
            assert b.corrections == pytest.approx(a.corrections, abs=2.e-12, rel=0.)
            assert 0. <= b.residual < 1.e-10 and 0. <= b.scalar_residual < 1.e-10
            assert 0. <= b.divergence_inf < 1.e-10 and 0. <= b.continuity_residual < 1.e-10


def test_identical_parameters_do_not_grant_state_ownership(cpu, cuda_modules, request):
    _, create = cuda_modules
    first = create(cpu, graph=False)
    request.addfinalizer(first.close)
    second = create(cpu, graph=False)
    request.addfinalizer(second.close)
    state = first.upload_state(cpu.initial())
    with pytest.raises(ValueError):
        second.vector(state)


def test_rejected_pi_attempt_replays_on_cpu(cpu, gpu):
    from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive

    scheme = SDIRK3MRSAV(gamma=1000.)
    initial = gpu.initial()
    trace = []
    run = integrate_adaptive(
        gpu, scheme, initial, .02, .02, controller=PIController(atol=1.e-7, rtol=1.e-5, max_step=.02),
        scalar_control=ScalarErrorControl(atol=1.e-6, gamma=1000.), on_accept=trace.append)
    assert run.status == 'complete', run.error
    assert not run.attempts[0]['accepted'] and run.attempts[0]['reason'] == 'error_exceeded'
    np.testing.assert_array_equal(gpu.vector(initial).get(), cpu.vector(cpu.initial()))
    steps = [a['step'] for a in run.attempts if a['accepted']]
    assert len(trace) == len(steps) == run.accepted_steps
    host = cpu.initial()
    for dt, state in zip(steps, trace, strict=True):
        host = scheme.step(cpu, host, dt).state
        np.testing.assert_allclose(gpu.vector(state).get(), cpu.vector(host), rtol=0., atol=1.e-12)
        assert state.r == pytest.approx(host.r, rel=0., abs=1.e-12)
