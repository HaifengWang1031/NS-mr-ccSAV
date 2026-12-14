"""Compare CUDA double-solenoidal Legendre MHD against the CPU weak equations."""
from importlib.util import find_spec
from typing import Any

import numpy as np
import pytest

from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD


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
    from solver_gpu.spectral import CudaLegendreMHD

    return cp, CudaLegendreMHD


@pytest.fixture(params=['direct', 'woodbury'])
def cuda(cuda_modules, request):
    cp, model = cuda_modules

    def create(cpu, **kwargs):
        gpu = model(cpu.space, cpu.nu, cpu.eta, linear_solver=request.param, **kwargs)
        request.addfinalizer(gpu.close)
        return gpu

    return cp, create


def test_mass_projection_removes_both_gradients_and_keeps_tangential_flux(cuda):
    cp, create = cuda
    cpu = LegendreMHD(Space(7, 1.3, .8), nu=.02, eta=.035)
    gpu = create(cpu)
    lx, ly = cpu.space.lx, cpu.space.ly
    x, y = 2*cpu.x/lx-1, 2*cpu.y/ly-1
    # grad(x*y) drives only pressure. Add grad(X*Y) in physical coordinates
    # to the curl of a=(1-x²)(1-y²)=4/9 phi_0(x) phi_0(y).
    bx, by = -4*y*(1-x*x)/ly, 4*x*(1-y*y)/lx
    load = cpu.load(2*y/lx, 2*x/ly, bx+cpu.y, by+cpu.x)
    result = gpu.solve(cp.asarray(load), mass=1., viscosity=0.)
    z = np.zeros(3*cpu.modes)
    z[2*cpu.modes] = 4/9
    p = np.zeros((cpu.n+2, cpu.n+2))
    p[1, 1] = 1.
    np.testing.assert_allclose(result.velocity.get(), z, atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(result.pressure.get(), p.ravel(), atol=2.e-10, rtol=0.)


def test_odd_batches_check_both_equations_and_keep_previous_responses(cuda):
    cp, create = cuda
    cpu = LegendreMHD(Space(10, 1.5, .8), nu=.02, eta=.035)
    gpu = create(cpu)
    rng = np.random.default_rng(615)
    columns = [rng.normal(size=3*cpu.modes), 1.e-4*rng.normal(size=3*cpu.modes), np.zeros(3*cpu.modes)]
    rhs = [cp.asarray(f) for f in columns]
    saved: list[tuple[Any, ...]] = []
    for shift in (0., .01, .01, .002):
        expected = cpu.solve_columns(columns, mass=.8, viscosity=shift)
        actual = gpu.solve_columns(rhs, mass=.8, viscosity=shift)
        saved.append((shift, expected, actual))
    metrics = gpu.performance_metrics()
    assert metrics['stokes_factorizations'] == metrics['magnetic_factorizations'] == 3

    # Read after all replays to catch accidental aliasing of solver scratch space.
    for shift, expected, actual in saved:
        for f, a, b in zip(columns, expected, actual, strict=True):
            z, p = b.velocity.get(), b.pressure.get()
            np.testing.assert_allclose(z, a.velocity, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(p, a.pressure, atol=2.e-10, rtol=0.)
            lhs = .8*cpu.mass(z)+shift*cpu.apply_K(z)+cpu.apply_G(p)
            np.testing.assert_allclose(lhs, f, atol=2.e-10, rtol=0.)
            assert 0. <= b.residual < 2.e-10
            assert 0. <= b.divergence_inf < 2.e-10
            assert cpu.physical_divergence_inf(z) < 2.e-10


def _coupled_state(cpu):
    # Curls of two different potentials on the physical rectangle.
    lx, ly = cpu.space.lx, cpu.space.ly
    x, y = cpu.x/lx, cpu.y/ly
    f, g = x*(1-x), y*(1-y)
    df, dg = (1-2*x)/lx, (1-2*y)/ly
    u = 20*f**2*(1+x)*(2*g*dg*(1-y/2)-g**2/(2*ly))
    v = -20*(2*f*df*(1+x)+f**2/lx)*g**2*(1-y/2)
    bx = (f+f**2)*dg*(1+2*g)
    by = -df*(1+2*f)*(g+g**2)
    z = cpu.project(u, v, bx, by)
    cut = 2*cpu.modes
    nonlinear = cpu.nonlinear(z)
    assert abs(z[cut:] @ nonlinear[cut:]) > 1.e-7
    return cpu.state(0., z, r=.1)


def _check_state(cpu, gpu, expected, actual):
    host = gpu.download_state(actual)
    assert host.t == pytest.approx(expected.t, abs=1.e-15, rel=0.)
    assert host.r == pytest.approx(expected.r, abs=2.e-11, rel=0.)
    z = cpu.vector(host)
    np.testing.assert_allclose(z, cpu.vector(expected), atol=2.e-10, rtol=0.)
    assert cpu.physical_divergence_inf(z) < 2.e-10
    diagnostics = gpu.diagnostics(actual)
    for key, value in cpu.diagnostics(expected).items():
        assert diagnostics[key] == pytest.approx(value, abs=2.e-10, rel=0.)
    assert 0. <= diagnostics['divergence_inf'] < 2.e-10
    assert 0. <= diagnostics['magnetic_divergence_inf'] < 2.e-10


@pytest.mark.parametrize('steps', [(.002,)*3, (.001, .002, .0015)], ids=['fixed', 'variable'])
def test_coupled_stages_pressure_and_embedded_estimate(cuda, steps):
    _, create = cuda
    cpu = LegendreMHD(Space(9, 1.5, 1.), nu=.02, eta=.035)
    host = _coupled_state(cpu)
    force = cpu.load(.08*cpu.y, .01*cpu.x, .05*cpu.y, .02*cpu.x)
    if len(set(steps)) == 1:
        cpu.force = lambda t: force
        gpu = create(cpu, force=force)
    else:
        cpu.force = lambda t: (1+20*t)*force
        gpu = create(cpu, force=cpu.force)
    resident = gpu.upload_state(host)
    scheme = SDIRK3MRSAV(gamma=2.)
    for dt in steps:
        expected = scheme.step(cpu, host, dt)
        actual = scheme.step(gpu, resident, dt)
        _check_state(cpu, gpu, expected.state, actual.state)
        assert actual.embedded_velocity is not None and expected.embedded_velocity is not None
        np.testing.assert_allclose(actual.embedded_velocity.get(), expected.embedded_velocity,
                                   atol=2.e-10, rtol=0.)
        assert len(actual.stages) == 4
        for a, b in zip(expected.stages, actual.stages, strict=True):
            np.testing.assert_allclose(b.pressure.get(), a.pressure, atol=2.e-8, rtol=0.)
            assert b.corrections == pytest.approx(a.corrections, abs=2.e-11, rel=0.)
            assert 0. <= b.residual < 2.e-10 and 0. <= b.scalar_residual < 2.e-10
            assert 0. <= b.continuity_residual < 2.e-10 and 0. <= b.divergence_inf < 2.e-10
        host, resident = expected.state, actual.state
    metrics = gpu.performance_metrics()
    assert metrics['stokes_factorizations'] == metrics['magnetic_factorizations'] == len(set(steps))


@pytest.mark.parametrize(('gamma', 'dt', 'scalar_atol', 'reason'), [
    (1., .03, 1.e-4, 'error_u'), (100., .005, 1.e-6, 'error_r'),
])
def test_pi_rejection_keeps_both_fields_and_replays_each_accepted_node(cuda, gamma, dt, scalar_atol, reason):
    _, create = cuda
    cpu = LegendreMHD(Space(9, 1.5, 1.), nu=.02, eta=.035)
    gpu = create(cpu)
    initial = _coupled_state(cpu)
    resident = gpu.upload_state(initial)
    scheme = SDIRK3MRSAV(gamma=gamma)
    nodes: list[object] = []
    result = integrate_adaptive(
        gpu, scheme, resident, dt, dt, controller=PIController(atol=1.e-8, rtol=1.e-5, max_step=dt),
        scalar_control=ScalarErrorControl(atol=scalar_atol, gamma=gamma), on_accept=nodes.append,
    )
    assert result.status == 'complete', result.error
    first = result.attempts[0]
    assert not first['accepted'] and first['reason'] == 'error_exceeded'
    assert float(first[reason]) > 1. > min(float(first['error_u']), float(first['error_r']))
    before = gpu.download_state(resident)
    np.testing.assert_array_equal(cpu.vector(before), cpu.vector(initial))
    assert (before.t, before.r) == (initial.t, initial.r)
    steps = [float(a['step']) for a in result.attempts if a['accepted']]
    assert len(steps) == result.accepted_steps > 1 and result.final.t == dt
    host = initial
    for h, node in zip(steps, nodes, strict=True):
        host = scheme.step(cpu, host, h).state
        _check_state(cpu, gpu, host, node)


def test_two_column_graph_reloads_both_shifts_and_preserves_results(cuda):
    cp, create = cuda
    cpu = LegendreMHD(Space(9, 1.3, .8), .02, .035)
    gpu = create(cpu)
    rng = np.random.default_rng(168)
    saved: list[tuple[Any, ...]] = []
    for mass, shift in ((1., .003), (.5, 0.), (.7, .01), (1., .003)):
        rhs = list(rng.normal(size=(2, 3*cpu.modes)))
        expected = cpu.solve_columns(rhs, mass=mass, viscosity=shift)
        actual = gpu.solve_columns([cp.asarray(f) for f in rhs], mass=mass, viscosity=shift)
        saved.extend(zip(expected, actual, strict=True))
    for a, b in saved:
        np.testing.assert_allclose(a.velocity, b.velocity.get(), atol=2.e-10, rtol=0.)
        assert b.residual < 1.e-10
    assert gpu.performance_metrics()['magnetic_factorizations'] == 4


def test_shared_workspace_preserves_trials_across_streams_and_pool_release(cuda):
    """Flux, response checks and stage checks all reuse the model's BLAS workspace."""
    cp, create = cuda
    cpu = LegendreMHD(Space(10, 1.3, .8), .02, .035)
    gpu = create(cpu)
    host = _coupled_state(cpu)
    resident = gpu.upload_state(host)
    scheme = SDIRK3MRSAV(gamma=2.)
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    uploaded = cp.cuda.get_current_stream().record()
    saved = []
    for stream, dt in zip([*streams, streams[0]], (.001, .002, .0015), strict=True):
        stream.wait_event(uploaded)
        with stream:
            # Start from the same state so successive replays have independent inputs.
            trial = scheme.step(gpu, resident, dt)
        saved.append((scheme.step(cpu, host, dt), trial))
        cp.get_default_memory_pool().free_all_blocks()

    for stream in streams:
        stream.synchronize()
    for expected, actual in saved:
        _check_state(cpu, gpu, expected.state, actual.state)
        np.testing.assert_allclose(actual.embedded_velocity.get(), expected.embedded_velocity,
                                   atol=2.e-10, rtol=0.)
        for a, b in zip(expected.stages, actual.stages, strict=True):
            np.testing.assert_allclose(b.pressure.get(), a.pressure, atol=2.e-8, rtol=0.)
    gpu.close()  # The fixture closes a second time.


def test_replayed_pair_detects_a_highest_mode_magnetic_divergence_in_one_column(cuda):
    cp, create = cuda
    n = 8
    cpu = LegendreMHD(Space(n, 1.3, .8), .02, .035)
    gpu = create(cpu)
    # The last potential mode generates P_(n+1)(x) P_n(y) in Bx.
    z = np.zeros(3*cpu.modes)
    z[-1] = 1.
    rhs = cp.asarray(cpu.mass(z))
    strided = cp.asarray(z[::-1].copy())[::-1]
    np.testing.assert_allclose(gpu.mass(strided).get(), cpu.mass(z), atol=2.e-13, rtol=0.)
    loads = cp.stack((cp.zeros_like(rhs), rhs))
    _, _, clean = gpu._responses(loads, 1., 0.)

    # Perturb only the independent x derivative after capture. The extra term
    # in div(B) is delta * 2(2n+1)/Ly * P_0(x) P_n(y), absent in column zero.
    delta = .125
    gpu.X.d[0, n+1] += delta
    _, _, replayed = gpu._responses(loads, 1., 0.)
    modal = delta*2*(2*n+1)/cpu.space.ly
    physical = modal*np.max(np.abs(cpu.Y.polys[:, n]))
    np.testing.assert_array_equal(clean.get()[:, 2], [1., 1.])
    np.testing.assert_allclose(replayed.get()[:, 1:], [[0., 1., 0.], [modal, 0., physical]],
                               atol=2.e-10, rtol=0.)
    with pytest.raises(RuntimeError, match='MHD response failed'):
        gpu.solve_columns([loads[1], loads[0]], mass=1., viscosity=0.)
