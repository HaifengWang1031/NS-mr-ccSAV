"""CUDA Legendre regressions against manufactured fields and CPU sparse direct."""
from importlib.util import find_spec

import numpy as np
import pytest

from solver.adaptivity import IController, ScalarErrorControl, integrate_adaptive
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.lifting import LidLifting, regularised
from solver.spectral.model import SpectralModel


@pytest.fixture(scope='module')
def cuda():
    if find_spec('cupy') is None or find_spec('solver_gpu') is None:
        pytest.skip('optional CUDA backend is not installed')
    import cupy as cp

    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not count:
        pytest.skip('No visible CUDA device')
    from solver_gpu.spectral import CudaSpectral

    return cp, CudaSpectral


def _velocity(model):
    def f(q):
        return q**2*(1-q)**2

    def df(q):
        return 2*q*(1-q)*(1-2*q)

    lx, ly = model.space.lx, model.space.ly
    return np.r_[model.project(lambda x, y: f(x/lx)*df(y/ly)/ly),
                 model.project(lambda x, y: -df(x/lx)*f(y/ly)/lx)]


@pytest.mark.parametrize('size', [1, 9, 73, 193, 385])
def test_known_shifted_stokes(cuda, size):
    cp, CudaSpectral = cuda
    space = Space(size, 1.3, .8)
    cpu, gpu = SpectralModel(space, .1), CudaSpectral(space, .1)
    velocity = _velocity(cpu) if size > 1 else np.array([.1, -.2])
    pressure = np.zeros(cpu.modes)
    if size > 1:
        pressure[[1, size, size+2, -1]] = [.14, -.21, .04, .002]
    mass, viscosity = (0., .13) if size == 9 else (1., 3e-5)
    rhs = mass*velocity + viscosity*cpu.apply_K(velocity) + cpu.apply_G(pressure)
    # The packed parity transform uses cuBLAS on the caller's stream.
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True):
        columns = [cp.asarray(rhs), cp.zeros(rhs.shape, dtype=cp.float64)]
        first, zero = gpu.solve_columns(columns, mass=mass, viscosity=viscosity)
    np.testing.assert_allclose(first.velocity.get(), velocity, rtol=0, atol=2e-10)
    np.testing.assert_allclose(first.pressure.get(), pressure, rtol=0, atol=2e-10)
    assert first.pressure.get()[0] == 0.
    if size > 1:
        assert cpu.max_abs(cpu.apply_D(first.velocity.get())) < 2e-11
    assert first.residual < 2e-11
    np.testing.assert_array_equal(zero.velocity.get(), 0.)
    np.testing.assert_array_equal(zero.pressure.get(), 0.)


def test_mass_inner_rejects_truncated_resident_field(cuda):
    cp, CudaSpectral = cuda
    model = CudaSpectral(Space(3), .1)
    short = cp.ones(2*model.modes, dtype=cp.float64)[:1]
    with pytest.raises(ValueError):
        model.inner(short, short)


def test_stokes_rejects_unconverged_tiny_pressure_load(cuda):
    cp, CudaSpectral = cuda
    space = Space(11, 1.3, .8)
    gpu = CudaSpectral(space, .1, max_iterations=1)
    # The original weak absolute residual can be small just because the RHS is small.
    rhs = cp.asarray(1e-10*np.random.default_rng(21).normal(size=2*space.velocity_dofs))
    with pytest.raises(RuntimeError, match='CUDA spectral Stokes residual'):
        gpu.solve(rhs, mass=1., viscosity=.025)


@pytest.mark.parametrize('with_lid', [False, True])
def test_adaptive_stages_against_cpu_direct(cuda, with_lid):
    cp, CudaSpectral = cuda
    space = Space(11, 1.3, .8)
    lifting = LidLifting(space, regularised) if with_lid else None
    projector = SpectralModel(space, .1)
    load = _velocity(projector)

    def amplitude(t):
        return 1+20*(t-.125)

    # Reuse a host buffer with the lid and a resident buffer without it.
    xp = np if with_lid else cp
    base = xp.asarray(load)
    reusable = xp.empty_like(base)
    direct = SpectralModel(space, .1, lifting=lifting, force=lambda t: amplitude(t)*load)
    gpu = CudaSpectral(space, .1, lifting=lifting,
                       force=lambda t: xp.multiply(base, amplitude(t), out=reusable))
    initial_velocity = direct.solve(direct.zero_velocity(), mass=0., viscosity=.1).velocity if with_lid else load
    initial = direct.state(.125, initial_velocity, r=.2)
    scheme = SDIRK3MRSAV(gamma=1000.)
    options = {'controller': IController(atol=1e-6, rtol=1e-3, max_step=.002),
               'scalar_control': ScalarErrorControl(atol=1e-4, gamma=1000.)}
    expected = integrate_adaptive(direct, scheme, initial, .002, .002, **options)
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True):
        resident = gpu.upload_state(initial)
        actual = integrate_adaptive(gpu, scheme, resident, .002, .002, **options)
    for run in (expected, actual):
        assert run.status == 'complete', run.error
        assert not run.attempts[0]['accepted']
        assert run.attempts[0]['error_r'] > 1
    assert actual.accepted_steps == expected.accepted_steps
    np.testing.assert_allclose(actual.times, expected.times, atol=2e-11, rtol=0)

    # Replay the exact CUDA time schedule with the independent direct factorization.
    replay = integrate(direct, scheme, initial, list(np.diff(actual.times)))
    assert replay.status == 'complete', replay.error
    state = gpu.download_state(actual.final)
    change = direct.vector(state)-direct.vector(replay.final)
    assert np.max(np.abs(change)) < 2e-10
    assert state.r == pytest.approx(replay.final.r, abs=2e-11, rel=0)
    assert actual.diagnostics[-1] == pytest.approx(replay.diagnostics[-1], abs=2e-9, rel=0)
    for stage, reference in zip(actual.final_stages, replay.final_stages, strict=True):
        p = gpu.download_stage_pressure(stage)
        assert p[0] == 0.
        np.testing.assert_allclose(p, reference.pressure, atol=2e-8, rtol=0)
        assert stage.continuity_residual < 2e-10
        assert stage.residual < 2e-10
        assert stage.scalar_residual < 2e-10
        assert stage.divergence_inf == pytest.approx(reference.divergence_inf, abs=2e-9, rel=0)
        assert stage.corrections == pytest.approx(reference.corrections, abs=2e-11, rel=0)
    np.testing.assert_array_equal(gpu.download_state(resident).u, initial.u)
    np.testing.assert_array_equal(gpu.download_state(resident).v, initial.v)


@pytest.mark.parametrize('size,with_lid', [(385, False), (384, True)])
def test_dealiased_fold_preserves_high_modes_on_rectangle(cuda, size, with_lid):
    cp, CudaSpectral = cuda
    space = Space(size, 1.7, .6)
    lifting = LidLifting(space, regularised) if with_lid else None
    gpu = CudaSpectral(space, .1, lifting=lifting)
    cpu = SpectralModel(space, .1, lifting=lifting)
    coefficients = np.zeros((2, size, size))
    indices = np.array([0, 1, 2, 173, 248, size-3, size-2, size-1])
    coefficients[:, indices[:, None], indices] = np.random.default_rng(59).normal(size=(2, len(indices), len(indices)))*.01
    velocity = coefficients.ravel()
    # CPU uses the full Gauss quadrature (below its folding threshold).
    found, _ = gpu._quadrature.nonlinear(cp.asarray(velocity))
    np.testing.assert_allclose(found.get(), cpu.nonlinear(velocity), atol=2e-11, rtol=2e-9)
    assert float(gpu._quadrature.divergence_inf(cp.asarray(velocity))) == pytest.approx(
        cpu.physical_divergence_inf(velocity), abs=2e-9, rel=0,
    )
