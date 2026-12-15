"""CUDA Taylor–Hood regressions against CPU direct solves and an exact P1 pressure."""
from importlib.util import find_spec

import numpy as np
import pytest
from skfem import LinearForm, MeshTri, asm
from skfem.helpers import dot, grad, mul

from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.core import State
from solver.fem import FEMModel, MeshSpace, Space
from solver.integrate import integrate
from solver.schemes.sdirk3 import C, DHAT
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


@pytest.fixture(scope='module')
def cuda_fem():
    for package in ('cupy', 'nvmath'):
        if find_spec(package) is None:
            pytest.skip(f'Optional FEM CUDA dependency {package} is not installed')
    import cupy as cp

    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not count:
        pytest.skip('No visible CUDA device')
    from solver.fem.cuda import CudaFEM

    return CudaFEM


def _stretched_space() -> MeshSpace:
    return MeshSpace(MeshTri.init_tensor(
        np.array([0., .12, .35, .77, 1., 1.65, 2.]), np.array([0., .21, .45, .79, 1.]),
    ))


def test_p2_skew_load_and_divergence_against_scikit_fem(cuda_fem):
    import cupy as cp
    from solver.fem.cuda._quadrature import DeviceQuadrature

    cpu = FEMModel(_stretched_space(), nu=.1)
    velocity = np.random.default_rng(251).normal(size=len(cpu.free_dofs))
    field = cpu.velocity_basis.interpolate(cpu.full_velocity(velocity))

    @LinearForm
    def skew(v, w):
        u = w.u
        return .5*(dot(mul(grad(u), u), v) - dot(mul(grad(v), u), u))

    expected = asm(skew, cpu.velocity_basis, u=field)[cpu.free_dofs]
    assert np.max(np.abs(expected)) > .1
    quadrature = DeviceQuadrature(cpu)
    resident = cp.asarray(velocity)
    load = quadrature.convection_load(resident).get()
    np.testing.assert_allclose(load, expected, atol=2e-13, rtol=0)
    # The weak load already includes the quadrature weights. Pair it directly.
    assert abs(velocity @ load) < 2e-13
    divergence = quadrature.divergence(resident).get()
    np.testing.assert_allclose(divergence, field.grad[0, 0] + field.grad[1, 1], atol=2e-12, rtol=0)


def test_gradient_force_recovers_integral_zero_pressure(cuda_fem):
    cpu = FEMModel(_stretched_space(), nu=.1)
    # The exact P1 potential x - 1 has zero integral but nonzero nodal mean.
    potential = cpu.pressure_basis.doflocs[0] - 1.
    assert abs(potential.mean()) > .1
    load = cpu.project(lambda x, y: (1., 0.))
    gpu = cuda_fem(cpu.space, cpu.nu, force=lambda t: (1+t)*load)
    initial = cpu.state(.3, cpu.zero_velocity())
    dt = .002
    result = integrate(gpu, SDIRK3MRSAV(), gpu.upload_state(initial), [dt])
    assert result.status == 'complete', result.error
    final = gpu.download_state(result.final)
    np.testing.assert_allclose(cpu.vector(final), 0., atol=2e-10, rtol=0)
    assert abs(final.r) < 2e-10

    # For zero velocity the pressure balances only the weighted force.
    weights = DHAT @ (1+initial.t+dt*C[:4])
    for stage, weight in zip(result.final_stages, weights, strict=True):
        pressure = gpu.download_stage_pressure(stage)
        assert abs(cpu.pressure_integral(pressure)) < 2e-10
        np.testing.assert_allclose(pressure, weight*potential, atol=2e-8, rtol=0)
        np.testing.assert_allclose(-cpu.divergence.T @ pressure, weight*(cpu.mass @ load),
                                   atol=2e-10, rtol=0)


def test_mass_and_stokes_factors_survive_caller_stream_changes(cuda_fem):
    import cupy as cp

    cpu = FEMModel(_stretched_space(), nu=.1, fem_load_mode='weak')
    load = cpu.project(lambda x, y: (y*(1-y), 0.))
    cpu.force = lambda t: load
    initial = cpu.state(0., cpu.zero_velocity(), .2)
    scheme = SDIRK3MRSAV()
    from solver.fem import create_model
    gpu = create_model(cpu.space, cpu.nu, backend='cuda', force=load)
    assert isinstance(gpu, cuda_fem)
    try:
        resident = gpu.upload_state(initial)
        ready = cp.cuda.get_current_stream().record()
        a, b = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        for stream, dt in ((a, .001), (b, .002), (a, .002)):
            stream.wait_event(ready)
            with stream:
                result = scheme.step(gpu, resident, dt)
                velocity = cpu.vector(gpu.download_state(result.state))
            expected = scheme.step(cpu, initial, dt)
            np.testing.assert_allclose(velocity, cpu.vector(expected.state), atol=2e-10, rtol=0.)
    finally:
        gpu.close()


def _check_divergence(cpu: FEMModel, final: State, diagnostics: dict[str, float]) -> None:
    # Include the dependent P1 row. A weakly solenoidal P2 field still has
    # measurable physical divergence inside individual triangles.
    full = cpu.full_velocity(cpu.vector(final))
    rows = cpu.full_divergence @ full
    np.testing.assert_allclose(rows, 0., atol=2e-10, rtol=0)
    assert diagnostics['continuity_residual'] == pytest.approx(np.max(np.abs(rows)), abs=2e-13)
    gradient = cpu.velocity_basis.interpolate(full).grad
    div = gradient[0, 0] + gradient[1, 1]
    assert np.max(np.abs(div)) > .1
    assert diagnostics['divergence_inf'] == pytest.approx(np.max(np.abs(div)), abs=2e-10, rel=0)
    l2 = np.sqrt(np.sum(cpu.velocity_basis.dx*div**2))
    assert diagnostics['divergence_l2'] == pytest.approx(l2, abs=2e-10, rel=0)


@pytest.mark.parametrize('space', [Space(8, 4, lx=2.), _stretched_space()], ids=['uniform', 'stretched'])
def test_forced_joint_pi_rejection_and_accepted_stages(cuda_fem, space):
    import cupy as cp

    cpu = FEMModel(space, nu=.1)
    guess = cpu.project(lambda x, y: (3*x*(2-x)*y*(1-y), 0.))
    velocity = cpu.solve(guess, mass=1., viscosity=0.).velocity
    assert np.linalg.norm(cpu.nonlinear(velocity)) > .1
    load = cpu.project(lambda x, y: (y*(1-y), x*(2-x)*y))
    cpu.force = lambda _: load
    gpu = cuda_fem(space, cpu.nu, force=load, device=0)
    initial = cpu.state(.125, velocity, r=.2)
    resident = gpu.upload_state(initial)
    vector = gpu.vector(resident)
    assert isinstance(vector, cp.ndarray) and vector.dtype == np.float64
    mass_norm2 = velocity @ (cpu.mass @ velocity)
    assert gpu.inner(vector, vector) == pytest.approx(mass_norm2, rel=2e-12)

    # gamma*h = 2 makes only the scalar estimator reject the first trial.
    scheme = SDIRK3MRSAV(gamma=1000.)
    controller = PIController(atol=1e-5, rtol=1e-3, max_step=.002)
    scalar = ScalarErrorControl(atol=1e-4, gamma=scheme.gamma)
    expected = integrate_adaptive(cpu, scheme, initial, .004, .002, controller=controller, scalar_control=scalar)
    result = integrate_adaptive(gpu, scheme, resident, .004, .002, controller=controller, scalar_control=scalar)
    for run in (expected, result):
        assert run.status == 'complete', run.error
        first = run.attempts[0]
        assert not first['accepted'] and first['reason'] == 'error_exceeded'
        assert float(first['error_u']) < 1 < float(first['error_r'])
        assert run.accepted_steps >= 3
        assert run.attempts[1]['t'] == initial.t
        assert np.isnan(float(run.attempts[1]['previous_accepted_error_r']))
    assert [a['accepted'] for a in result.attempts] == [a['accepted'] for a in expected.attempts]
    for key, tolerance in [('step', 2e-11), ('error_u', 2e-6), ('error_r', 2e-6)]:
        np.testing.assert_allclose([float(a[key]) for a in result.attempts],
                                   [float(a[key]) for a in expected.attempts], rtol=2e-5, atol=tolerance)
    unchanged = gpu.download_state(resident)
    assert isinstance(unchanged, State)
    assert unchanged.t == initial.t and unchanged.r == initial.r
    np.testing.assert_array_equal(unchanged.u, initial.u)
    np.testing.assert_array_equal(unchanged.v, initial.v)

    # Replay the exact accepted CUDA schedule from the untouched initial state.
    steps = [float(a['step']) for a in result.attempts if a['accepted']]
    replay = integrate(cpu, scheme, initial, steps)
    assert replay.status == 'complete', replay.error
    final = gpu.download_state(result.final)
    assert final.t == expected.final.t
    assert final.r == pytest.approx(replay.final.r, abs=2e-10, rel=0)
    np.testing.assert_allclose(cpu.vector(final), cpu.vector(replay.final), atol=2e-10, rtol=0)
    _check_divergence(cpu, final, result.diagnostics[-1])
    for row, reference in zip(result.stages, replay.stages, strict=True):
        assert len(row) == 4
        for stage, target in zip(row, reference, strict=True):
            for key in ('residual', 'continuity_residual', 'scalar_residual'):
                assert 0. <= stage[key] < 2e-10
            assert stage['divergence_inf'] == pytest.approx(target['divergence_inf'], abs=2e-8, rel=0)
            assert stage['correction_count'] == 2
            assert stage['corrections'] == pytest.approx(target['corrections'], abs=2e-10, rel=0)
    for actual, cpu_stage in zip(result.final_stages, replay.final_stages, strict=True):
        pressure = gpu.download_stage_pressure(actual)
        assert abs(cpu.pressure_integral(pressure)) < 2e-10
        np.testing.assert_allclose(pressure, cpu_stage.pressure, atol=2e-8, rtol=0)
