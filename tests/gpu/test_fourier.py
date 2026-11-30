"""CUDA Fourier regressions with independent modal and CPU stage references."""
from importlib.util import find_spec

import numpy as np
import pytest

from solver.adaptivity import IController, ScalarErrorControl, integrate_adaptive
from solver.core import State
from solver.fourier import FourierMHD, FourierModel, FourierSpace, MHDState
from solver.fourier.forced_mhd import ForcedFourierMHD
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


@pytest.fixture(scope='module')
def cuda():
    if find_spec('cupy') is None or find_spec('solver_gpu') is None:
        pytest.skip('optional CUDA backend is not installed')
    import cupy as cp

    try:
        n = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not n:
        pytest.skip('No visible CUDA device')
    from solver_gpu.fourier import CudaForcedFourierMHD, CudaFourier, CudaFourierMHD

    return cp, CudaFourier, CudaFourierMHD, CudaForcedFourierMHD


@pytest.mark.parametrize('nx,ny', [(18, 15), (19, 17)])
def test_ns_shifted_known_pressure_velocity_and_mean(cuda, nx, ny):
    cp, CudaFourier, _, _ = cuda
    space = FourierSpace(nx, ny, 3., 5.)
    model = CudaFourier(space, .1)
    x, y = 2*np.pi*space.x/space.lx, 2*np.pi*space.y/space.ly
    kx, ky = 2*np.pi/space.lx, 2*np.pi/space.ly
    p = np.sin(x)*np.cos(2*y)
    mass, viscosity = 1.3, .07
    # Each velocity component is independent of its differentiation axis.
    u, v = .24+np.sin(y), -.13+np.cos(x)
    f = np.array([mass*u+viscosity*ky**2*np.sin(y)+kx*np.cos(x)*np.cos(2*y),
                  mass*v+viscosity*kx**2*np.cos(x)-2*ky*np.sin(x)*np.sin(2*y)])
    rhs = cp.asarray(space.to_spectral(f))
    first, second = model.solve_columns([rhs, 2*rhs], mass=mass, viscosity=viscosity)
    for scale, response in ((1., first), (2., second)):
        a = model.download_state(model.state(0., response.velocity))
        np.testing.assert_allclose((a.u, a.v), scale*np.array([u, v]), atol=8e-14, rtol=0)
        np.testing.assert_allclose(response.pressure.get(), scale*space.to_spectral(p), atol=8e-14, rtol=0)
        assert response.pressure[0,0] == 0.
        assert response.divergence_inf < 1e-13
    assert model.inner(first.velocity, second.velocity) == pytest.approx(
        2*space.area*np.mean(u*u+v*v), rel=2e-14, abs=0)
    with pytest.raises(ValueError, match='zero-mean'):
        model.solve(rhs, mass=0., viscosity=viscosity)
    rhs[:,0,0] = 0.
    steady = model.solve(rhs, mass=0., viscosity=viscosity)
    np.testing.assert_array_equal(steady.velocity[:,0,0].get(), 0.)
    np.testing.assert_allclose(steady.pressure.get(), space.to_spectral(p), atol=8e-14, rtol=0)
    rhs[0,0,6 if nx == 18 else 7] = 1.
    with pytest.raises(ValueError, match='band'):
        model.nonlinear(rhs)


def test_ns_skew_retains_gradient_and_divergence_correction(cuda):
    cp, CudaFourier, _, _ = cuda
    s = FourierSpace(18, 15, 2.4, 1.7)
    model = CudaFourier(s, .1)
    # Deliberately nonsolenoidal, with energy at both strict cutoff edges.
    values = np.random.default_rng(341).normal(size=(2, *s.shape))
    z = s.to_spectral(values)
    rhs = model.nonlinear(cp.asarray(z)).get()
    reference = FourierModel(s, .1).nonlinear(z)
    np.testing.assert_allclose(rhs, reference, atol=4e-14, rtol=0)
    assert not np.any(rhs[..., ~s.mask])
    assert abs(s.inner(z, rhs)) < 1e-13
    assert np.max(np.abs(s.divergence(rhs))) > 1e-2


def test_mhd_analytic_flux_and_full_response_check(cuda, monkeypatch):
    cp, _, CudaFourierMHD, _ = cuda
    from solver_gpu.fourier import _stage_ops

    monkeypatch.setattr(_stage_ops, '_MHD_STAGE_POINTS', 0)
    s = FourierSpace(20, 19)
    model = CudaFourierMHD(s, .02, .03)
    u, v = -np.sin(s.y), np.sin(s.x)
    b = np.array([-np.sin(s.y), np.sin(2*s.x)])
    z = model.vector(model.upload_state(MHDState(0., u, v, magnetic=b)))
    n = model.download_state(model.state(0., model.nonlinear(z)))
    x, y = s.x, s.y
    np.testing.assert_allclose([n.u,n.v], [-.6*np.sin(2*x)*np.cos(y), 1.2*np.cos(2*x)*np.sin(y)], atol=3e-14)
    np.testing.assert_allclose(n.magnetic, [(np.sin(2*x)-np.sin(x))*np.cos(y),
                                           (np.cos(x)-2*np.cos(2*x))*np.sin(y)], atol=3e-14)
    assert abs(model.inner(z, model.nonlinear(z))) < 1e-13
    bad = z.copy()
    bad[1,0] += cp.asarray(s.to_spectral(np.cos(s.x)))
    with pytest.raises(RuntimeError, match='divergence'):
        model.solve_columns([z, bad], mass=1., viscosity=.002)
    # Inspect the full-grid maximum when the deliberately divergent RHS is accepted.
    relaxed = CudaFourierMHD(s, .02, .03, tolerance=1.)
    measured = relaxed.solve_columns([z, bad], mass=1., viscosity=.002)
    assert measured[0].divergence_inf < 1e-13
    assert measured[1].divergence_inf == pytest.approx(1/(1+.002*.03/.02), rel=1e-13)


@pytest.mark.parametrize('nx,ny', [(21, 19), (22, 20)])
def test_tiled_mhd_keeps_dealiased_flux_on_rectangular_grids(cuda, monkeypatch, nx, ny):
    cp, _, CudaFourierMHD, _ = cuda
    from solver_gpu.fourier import _nonlinear

    # Exercise both parities, a short final slab, and modes near the strict cutoff.
    monkeypatch.setattr(_nonlinear, '_MHD_TILE_POINTS', 0)
    monkeypatch.setattr(_nonlinear, '_MHD_TILE_ROWS', 6)
    space = FourierSpace(nx, ny, 3., 4.)
    z = space.to_spectral(np.random.default_rng(34).normal(size=(2, 2, *space.shape)))
    model = CudaFourierMHD(space, .02, .03)
    got = model.nonlinear(cp.asarray(z)).get()
    expected = FourierMHD(space, .02, .03).nonlinear(z)
    np.testing.assert_allclose(got, expected, atol=4e-14, rtol=0.)
    assert not np.any(got[..., ~space.mask])


@pytest.mark.parametrize('kind', ['ns', 'mhd', 'forced'])
def test_shared_adaptive_stages_against_cpu(cuda, kind, monkeypatch):
    cp, CudaFourier, CudaFourierMHD, CudaForcedFourierMHD = cuda
    from solver_gpu.fourier import _stage_ops

    monkeypatch.setattr(_stage_ops, '_MHD_STAGE_POINTS', 0)
    s = FourierSpace(20 if kind == 'ns' else 19, 17)
    u, v = .1*np.sin(s.y)+.04, -.16*np.cos(2*s.x)
    r = .2
    forcing = s.to_spectral(np.array([.03+.1*np.cos(s.x), .12*np.sin(s.x)]))
    if kind == 'ns':
        # Exercise an internal rotating buffer, a gradient load and a mean load.
        base = cp.asarray(forcing)
        scratch = cp.empty_like(base)
        cpu = FourierModel(s, .03, force=lambda t: (1+4*t)*forcing)
        gpu = CudaFourier(s, .03, force=lambda t: cp.multiply(base, 1+4*t, out=scratch))
        initial = State(.05, u, v, r)
    else:
        # Exercise both signs of y and the last retained x bin in stage history.
        u = u+.011*np.cos(5*s.y)
        v = v+.013*np.sin(6*s.x)
        initial = MHDState(.05, u, v, r, magnetic=np.array([.05*np.sin(2*s.y), .18*np.cos(s.x)]))
        if kind == 'forced':
            source = s.to_spectral(np.array([[.1*np.sin(2*s.y), .01*np.ones(s.shape)],
                                             [.02*np.sin(s.y), .03*np.cos(s.x)]]))
            cpu = ForcedFourierMHD(s, .003, .004, drag=.1, force=source)
            gpu = CudaForcedFourierMHD(s, .003, .004, drag=.1, force=source)
        else:
            cpu, gpu = FourierMHD(s, .03, .045), CudaFourierMHD(s, .03, .045)
    scheme = SDIRK3MRSAV(1000.)
    controller = IController(atol=1e-7, rtol=1e-4, max_step=.002)
    scalar = ScalarErrorControl(atol=1e-4, gamma=1000.)

    def run(model, state):
        return integrate_adaptive(model, scheme, state, .002, .002, controller=controller, scalar_control=scalar)

    expect = run(cpu, initial)
    resident = gpu.upload_state(initial)
    before = gpu.vector(resident).copy()
    got = run(gpu, resident)
    for result in (expect, got):
        assert result.status == 'complete', result.error
        assert not result.attempts[0]['accepted']
        assert result.attempts[0]['error_r'] > 1.
    assert [r['accepted'] for r in got.attempts] == [r['accepted'] for r in expect.attempts]
    np.testing.assert_allclose(got.times, expect.times, atol=3e-12, rtol=0)
    replay = integrate(cpu, scheme, initial, list(np.diff(got.times)))
    assert replay.status == 'complete', replay.error
    physical = gpu.download_state(got.final)
    for key in ('u', 'v') if kind == 'ns' else ('u', 'v', 'magnetic'):
        np.testing.assert_allclose(getattr(physical,key), getattr(replay.final,key), atol=4e-12, rtol=0)
    np.testing.assert_array_equal(gpu.vector(resident).get(), before.get())
    assert physical.r == pytest.approx(replay.final.r, rel=0, abs=2e-12)
    assert got.diagnostics[-1] == pytest.approx(replay.diagnostics[-1], rel=0, abs=2e-10)
    for stage, expected in zip(got.final_stages, replay.final_stages, strict=True):
        np.testing.assert_allclose(gpu.download_stage_pressure(stage), expected.pressure, atol=2e-10, rtol=0)
        assert stage.corrections == pytest.approx(expected.corrections, rel=0, abs=2e-12)
        assert max(stage.residual, stage.scalar_residual, stage.continuity_residual, stage.divergence_inf) < 2e-12
