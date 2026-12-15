"""CUDA moving-wall MHD, checked against an analytic equilibrium and CPU trials."""
import numpy as np
import pytest

from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd_lid import LegendreMHDLid
from tests.core.test_legendre_mhd_lid import B0, ETA, NU, Steady, steady
from tests.gpu.test_legendre_mhd import _check_state, cuda_modules


@pytest.fixture(params=['direct', 'woodbury'])
def cuda(cuda_modules, request):
    from solver.spectral.cuda import CudaLegendreMHDLid

    def create(cpu, **kwargs):
        gpu = CudaLegendreMHDLid(cpu.space, cpu.nu, cpu.eta, vertical_field=cpu.vertical_field,
                                lid=cpu.lid, linear_solver=request.param, **kwargs)
        request.addfinalizer(gpu.close)
        return gpu

    return cuda_modules[0], create


def test_compatible_lid_current_and_equilibrium_work(cuda, steady: Steady):
    cp, create = cuda
    cpu, z, exact = steady
    gpu = create(cpu, force=cpu.force(0.))
    start = cpu.state(0., z)
    state = gpu.upload_state(start)
    field = gpu.vector(state)
    nonlinear, work = gpu.nonlinear_with_lifting(field)
    assert isinstance(work, cp.ndarray)
    assert float(work) == pytest.approx(38154/4379375, abs=1.e-12, rel=0.)
    assert abs(float(field @ nonlinear + work)) < 1.e-12
    np.testing.assert_allclose(nonlinear.get(), cpu.nonlinear(z), atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(gpu.nonlinear(field).get(), nonlinear.get(), atol=2.e-11, rtol=0.)

    # The lift enters the stage force, never the homogeneous response columns.
    zero = cp.zeros_like(field)
    for response in gpu.solve_columns([zero, zero], mass=1., viscosity=.003):
        np.testing.assert_array_equal(response.velocity.get(), np.zeros_like(z))

    scheme = SDIRK3MRSAV(gamma=1.)
    for h in (.003, .009):
        state = scheme.step(gpu, state, h).state
    _check_state(cpu, gpu, cpu.state(.012, z), state)
    final = cpu.vector(gpu.download_state(state))
    np.testing.assert_allclose(cpu.sample(final)[:4], exact, atol=2.e-11, rtol=0.)
    x = np.linspace(0., cpu.space.lx, 35)
    u, v, bx, by, _, current = cpu.evaluate(gpu.download_state(state), x, np.array([cpu.space.ly]))
    np.testing.assert_allclose(by, B0, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(ETA*current-(u*by-v*bx), 0., atol=2.e-10, rtol=0.)


def _transient():
    cpu = LegendreMHDLid(Space(9, 1.3, .8), NU, ETA, vertical_field=B0)
    z = np.zeros(3*cpu.modes)
    z[2*cpu.modes] = .01
    return cpu, cpu.state(0., z, r=.01)


def test_changing_force_reuses_one_device_buffer(cuda):
    cp, create = cuda
    cpu, host = _transient()
    force = cpu.load(.08*cpu.y, .01*cpu.x, .05*cpu.y, .02*cpu.x)
    cpu.force = lambda t: (1+50*t)*force
    base = cp.asarray(force)
    scratch = cp.empty_like(base)

    def callback(t):
        # Each stage must retain its own sample before the next call overwrites it.
        cp.multiply(base, 1+50*t, out=scratch)
        return scratch

    gpu = create(cpu, force=callback)
    state = gpu.upload_state(host)
    scheme = SDIRK3MRSAV(gamma=2.)
    for dt in (.001, .001, .002):
        expected, actual = scheme.step(cpu, host, dt), scheme.step(gpu, state, dt)
        _check_state(cpu, gpu, expected.state, actual.state)
        for a, b in zip(expected.stages, actual.stages, strict=True):
            np.testing.assert_allclose(b.pressure.get(), a.pressure, atol=2.e-8, rtol=0.)
            assert b.corrections == pytest.approx(a.corrections, abs=2.e-11, rel=0.)
            assert 0. <= b.residual < 2.e-10 and 0. <= b.scalar_residual < 2.e-10
        host, state = expected.state, actual.state
    metrics = gpu.performance_metrics()
    assert metrics['stokes_factorizations'] == metrics['magnetic_factorizations'] == 2


def test_rejected_trial_keeps_both_fields_and_the_scalar(cuda):
    _, create = cuda
    cpu, initial = _transient()
    gpu = create(cpu)
    resident = gpu.upload_state(initial)
    scheme = SDIRK3MRSAV(gamma=1.)
    nodes: list[object] = []
    result = integrate_adaptive(
        gpu, scheme, resident, .003, .003, controller=PIController(atol=1.e-7, rtol=1.e-4, max_step=.003),
        scalar_control=ScalarErrorControl(atol=1.e-5, gamma=1.), on_accept=nodes.append,
    )
    assert result.status == 'complete', result.error
    first = result.attempts[0]
    assert not first['accepted'] and first['reason'] == 'error_exceeded'
    assert float(first['error_u']) > 1. > float(first['error_r'])
    before = gpu.download_state(resident)
    np.testing.assert_array_equal(cpu.vector(before), cpu.vector(initial))
    assert (before.t, before.r) == (initial.t, initial.r)
    host = initial
    steps = [float(a['step']) for a in result.attempts if a['accepted']]
    assert len(steps) == result.accepted_steps > 1 and result.final.t == .003
    for dt, node in zip(steps, nodes, strict=True):
        host = scheme.step(cpu, host, dt).state
        _check_state(cpu, gpu, host, node)
