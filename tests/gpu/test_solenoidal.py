"""CUDA curl-space Stokes and SDIRK3-mr-ccSAV against analytic data and CPU solves."""
from importlib.util import find_spec
from typing import Any

import numpy as np
import pytest
from numpy.polynomial import Legendre

from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.solenoidal_lifting import SolenoidalLid
from solver.spectral.solenoidal_model import SolenoidalModel


@pytest.fixture(scope='module')
def cuda_modules():
    for package in ('cupy', 'nvmath', 'solver_gpu'):
        if find_spec(package) is None:
            pytest.skip(f'Optional gpu-fem dependency {package} is not installed')
    import cupy as cp

    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not count:
        pytest.skip('No visible CUDA device')
    from solver_gpu.spectral import CudaSolenoidalSpectral

    return cp, CudaSolenoidalSpectral


@pytest.fixture(params=['direct', 'woodbury'])
def cuda(cuda_modules, request):
    cp, model = cuda_modules

    def create(space, nu, **kwargs):
        gpu = model(space, nu, linear_solver=request.param, **kwargs)
        request.addfinalizer(gpu.close)
        assert gpu.linear_solver == request.param
        return gpu

    return cp, create


def test_invalid_linear_solver(cuda_modules):
    _, model = cuda_modules
    with pytest.raises(ValueError):
        model(Space(5), .02, linear_solver='unknown')


@pytest.mark.parametrize('n', [3, 8, 11])
def test_zero_and_unresolved_pressure_gradient_columns(cuda, n):
    cp, create = cuda
    space = Space(n, 1.3, .8)
    cpu = SolenoidalModel(space, .02)
    gpu = create(space, .02)
    # p = L_n(xi) L_1(eta) lies just outside the old weak pressure space.
    lx, ly = space.lx, space.ly
    p = Legendre.basis(n)
    dx = cpu.project(lambda x, y: (2/lx)*p.deriv()(2*x/lx-1)*(2*y/ly-1), extra=8)
    dy = cpu.project(lambda x, y: (2/ly)*p(2*x/lx-1), extra=8)
    rhs = np.concatenate((dx, dy))
    load = cp.asarray(rhs)
    gradient, zero = gpu.solve_columns([load, cp.zeros_like(load)], mass=1., viscosity=.02)
    expected = np.zeros((n+2, n+2))
    expected[n, 1] = 1.
    pressure, velocity = gradient.pressure.get(), gradient.velocity.get()
    np.testing.assert_allclose(pressure, expected.ravel(), atol=2e-10, rtol=0.)
    np.testing.assert_allclose(velocity, 0., atol=2e-11)
    np.testing.assert_allclose(velocity + .02*cpu.apply_K(velocity) + cpu.apply_G(pressure),
                               rhs, atol=1e-9, rtol=0.)
    assert 0. <= gradient.residual < 2e-10 and 0. <= gradient.divergence_inf < 2e-10
    np.testing.assert_array_equal(zero.velocity.get(), np.zeros_like(rhs))
    np.testing.assert_array_equal(zero.pressure.get(), np.zeros_like(pressure))


def _flow(cuda, with_lid):
    _, create = cuda
    space = Space(9, 1.3, .8)
    lifting = SolenoidalLid(space) if with_lid else None
    cpu = SolenoidalModel(space, .02, lifting=lifting)

    def f(q):
        return q**2*(1-q)**2

    def df(q):
        return 2*q*(1-q)*(1-2*q)

    # Both states store only the homogeneous part of the total velocity.
    projector = SolenoidalModel(space, .02) if with_lid else cpu
    lx, ly = space.lx, space.ly
    velocity = projector.project_velocity(lambda x, y: 40*f(x/lx)*df(y/ly)/ly,
                                          lambda x, y: -40*df(x/lx)*f(y/ly)/lx)
    assert cpu.max_abs(cpu.nonlinear(velocity)) > .1
    cpu.force = lambda t: (1+10*t)*velocity
    gpu = create(space, .02, force=cpu.force, lifting=lifting)
    return cpu, gpu, cpu.state(0., velocity, r=.2)


def _check_state(cpu, gpu, expected, actual):
    state = gpu.download_state(actual)
    assert state.t == pytest.approx(expected.t, abs=1e-15, rel=0)
    assert state.r == pytest.approx(expected.r, abs=2e-11, rel=0)
    velocity = cpu.vector(state)
    np.testing.assert_allclose(velocity, cpu.vector(expected), atol=2e-10, rtol=0.)
    assert cpu.max_abs(cpu.apply_D(velocity)) < 2e-10
    assert cpu.physical_divergence_inf(velocity) < 2e-10
    assert gpu.diagnostics(actual) == pytest.approx(cpu.diagnostics(expected), abs=2e-9, rel=0)


def _check_stages(cpu, gpu, expected, actual):
    assert len(actual) == 4
    for a, b in zip(expected, actual, strict=True):
        pressure = gpu.download_stage_pressure(b)
        assert pressure.shape == ((cpu.space.size+2)**2,) and pressure[0] == 0.
        np.testing.assert_allclose(pressure, a.pressure, atol=2e-8, rtol=0.)
        assert b.corrections == pytest.approx(a.corrections, abs=2e-11, rel=0)
        assert 0. <= b.residual < 2e-10 and 0. <= b.scalar_residual < 2e-10
        assert 0. <= b.continuity_residual < 2e-10 and 0. <= b.divergence_inf < 2e-10


@pytest.mark.parametrize('with_lid', [False, True])
@pytest.mark.parametrize('steps', [(.002,)*3, (.001, .002, .0015)], ids=['fixed', 'variable'])
def test_nonlinear_stages_and_pressure(cuda, with_lid, steps):
    cpu, gpu, host = _flow(cuda, with_lid)
    resident = gpu.upload_state(host)
    scheme = SDIRK3MRSAV(gamma=2.)
    for dt in steps:
        expected = scheme.step(cpu, host, dt)
        actual = scheme.step(gpu, resident, dt)
        _check_state(cpu, gpu, expected.state, actual.state)
        _check_stages(cpu, gpu, expected.stages, actual.stages)
        host, resident = expected.state, actual.state
    per_stage = 2 if gpu.linear_solver == 'woodbury' else 1
    assert gpu.performance_metrics() == {'stokes_factorizations': len(set(steps)),
                                         'stokes_solves': 4*len(steps)*per_stage}


def test_scalar_rejection_preserves_input_and_replays_accepted_nodes(cuda):
    cpu, gpu, initial = _flow(cuda, with_lid=True)
    resident = gpu.upload_state(initial)
    scheme = SDIRK3MRSAV(gamma=1000.)
    accepted: list[object] = []
    result = integrate_adaptive(gpu, scheme, resident, .002, .002,
                                controller=PIController(atol=1e-6, rtol=1e-3, max_step=.002),
                                scalar_control=ScalarErrorControl(atol=1e-4, gamma=scheme.gamma),
                                on_accept=accepted.append)
    assert result.status == 'complete', result.error
    first = result.attempts[0]
    assert not first['accepted'] and first['reason'] == 'error_exceeded'
    assert float(first['error_u']) < 1. < float(first['error_r'])
    before = gpu.download_state(resident)
    np.testing.assert_array_equal(cpu.vector(before), cpu.vector(initial))
    assert before.t == initial.t and before.r == initial.r
    steps = [float(a['step']) for a in result.attempts if a['accepted']]
    assert len(steps) == result.accepted_steps > 1 and result.final.t == .002
    state = initial
    for dt, actual in zip(steps, accepted, strict=True):
        replay = scheme.step(cpu, state, dt)
        state = replay.state
        _check_state(cpu, gpu, state, actual)
    _check_stages(cpu, gpu, replay.stages, result.final_stages)


def test_replayed_stage_rechecks_the_current_pressure(cuda, monkeypatch):
    _, gpu, initial = _flow(cuda, with_lid=True)
    state = gpu.upload_state(initial)
    scheme = SDIRK3MRSAV(gamma=2.)
    scheme.step(gpu, state, .001)  # Capture all graphs with valid stage data.
    stage = type(gpu._sdirk3_mrsav_device(state))
    check = stage.check

    def corrupt_pressure(self, velocity, pressure, *args, **kwargs):
        # Perturb only the combined pressure after both linear solves have passed.
        pressure = pressure.copy()
        pressure[1] += .1
        return check(self, velocity, pressure, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(stage, 'check', corrupt_pressure)
        with pytest.raises(RuntimeError, match='SAV stage residuals'):
            scheme.step(gpu, state, .002)
    assert scheme.step(gpu, state, .002).state.t == .002


def test_odd_batch_exact_shift_reuse_and_state_validation(cuda):
    cp, create = cuda
    space = Space(12, 1.5, .75)
    cpu = SolenoidalModel(space, .05)
    gpu = create(space, .05)
    rng = np.random.default_rng(76)
    columns = [rng.normal(size=2*cpu.modes) for _ in range(3)]
    with pytest.raises(ValueError, match='divergence-free'):
        gpu.state(0., cp.asarray(columns[0]))
    for shift in (.01, .01, .02):
        actual = gpu.solve_columns([cp.asarray(col) for col in columns], mass=1., viscosity=shift)
        reference = cpu.solve_columns(columns, mass=1., viscosity=shift)
        assert len(actual) == len(columns)
        for a, b in zip(actual, reference, strict=True):
            velocity = a.velocity.get()
            np.testing.assert_allclose(velocity, b.velocity, atol=2e-11, rtol=0.)
            np.testing.assert_allclose(a.pressure.get(), b.pressure, atol=2e-10, rtol=0.)
            assert cpu.max_abs(cpu.apply_D(velocity)) < 2e-10
    assert gpu.performance_metrics() == {'stokes_factorizations': 2, 'stokes_solves': 6}


def test_flux_replay_retains_both_load_and_lid_work_across_streams(cuda_modules):
    cp, create = cuda_modules
    space = Space(15, 1.5, .75)
    lid = SolenoidalLid(space)
    cpu = SolenoidalModel(space, .05, lifting=lid)
    gpu = create(space, .05, lifting=lid, linear_solver='woodbury')
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    rng = np.random.default_rng(873)
    inputs = [.02*(cpu.stokes.Z @ rng.normal(size=13**2)) for _ in range(4)]
    fields = [cp.asarray(velocity) for velocity in inputs]
    cp.cuda.get_current_stream().synchronize()
    results = []
    try:
        for i, field in enumerate(fields):
            with streams[i % 2]:
                results.append(gpu._quadrature.nonlinear(field))
            cp.get_default_memory_pool().free_all_blocks()
        for stream in streams:
            stream.synchronize()
        for velocity, (load, work) in zip(inputs, results, strict=True):
            expected, power = cpu.nonlinear_with_lifting(velocity)
            np.testing.assert_allclose(load.get(), expected, atol=2.e-11, rtol=0.)
            assert float(work) == pytest.approx(power, abs=2.e-13, rel=0.)
    finally:
        gpu.close()
    with pytest.raises(RuntimeError, match='closed'):
        gpu._quadrature.nonlinear(fields[0])


@pytest.mark.parametrize('solver, solves', [('direct', 5), ('woodbury', 8)])
def test_solutions_survive_shift_batch_and_stream_changes(cuda_modules, solver, solves):
    cp, model = cuda_modules
    space = Space(15, 1.5, .75)
    cpu = SolenoidalModel(space, .05)
    gpu = model(space, .05, linear_solver=solver)
    rng = np.random.default_rng(291)
    streams = (cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True))
    cp.cuda.get_current_stream().synchronize()
    saved: list[tuple[Any, Any]] = []
    try:
        for stream, count, shift in [(streams[0], 2, .01), (streams[1], 3, .004),
                                     (streams[0], 2, .004), (streams[1], 2, .008)]:
            columns = list(rng.normal(size=(count, 2*cpu.modes)))
            expected = cpu.solve_columns(columns, mass=1., viscosity=shift)
            with stream:
                actual = gpu.solve_columns([cp.asarray(col) for col in columns], mass=1., viscosity=shift)
                stream.synchronize()
            saved.extend(zip(actual, expected, strict=True))
            cp.get_default_memory_pool().free_all_blocks()
        assert gpu.performance_metrics() == {'stokes_factorizations': 3, 'stokes_solves': solves}
        # Read every result only after the last replay, so output aliasing is visible.
        for result, reference in saved:
            np.testing.assert_allclose(result.velocity.get(), reference.velocity, atol=2e-11, rtol=0.)
            np.testing.assert_allclose(result.pressure.get(), reference.pressure, atol=2e-10, rtol=0.)
    finally:
        gpu.close()
    gpu.close()
    with pytest.raises(RuntimeError, match='closed'):
        gpu.solve(cp.zeros(2*cpu.modes), mass=1., viscosity=.01)
