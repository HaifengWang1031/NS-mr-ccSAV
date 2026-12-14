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
    assert first.velocity.shape == (1, *space.spectral_shape)
    rhs[:,0,0] = 0.
    small = rhs.copy()
    small[0, 0, 0] = 1e-7
    with pytest.raises(ValueError, match='zero-mean'):
        model.solve_columns([rhs*1e8, small], mass=0., viscosity=viscosity)
    steady = model.solve(rhs, mass=0., viscosity=viscosity)
    np.testing.assert_array_equal(steady.velocity[:,0,0].get(), 0.)
    np.testing.assert_allclose(steady.pressure.get(), space.to_spectral(p), atol=8e-14, rtol=0)
    rhs[0,0,6 if nx == 18 else 7] = 1.
    with pytest.raises(ValueError, match='band'):
        model.cartesian_nonlinear(rhs)


def test_ns_skew_retains_gradient_and_divergence_correction(cuda):
    cp, CudaFourier, _, _ = cuda
    s = FourierSpace(18, 15, 2.4, 1.7)
    model = CudaFourier(s, .1)
    # Deliberately nonsolenoidal, with energy at both strict cutoff edges.
    values = np.random.default_rng(341).normal(size=(2, *s.shape))
    z = s.to_spectral(values)
    rhs = model.cartesian_nonlinear(cp.asarray(z)).get()
    reference = FourierModel(s, .1).cartesian_nonlinear(z)
    np.testing.assert_allclose(rhs, reference, atol=4e-14, rtol=0)
    assert not np.any(rhs[..., ~s.mask])
    assert abs(s.inner(z, rhs)) < 1e-13
    assert np.max(np.abs(s.divergence(rhs))) > 1e-2


@pytest.mark.parametrize('nx,ny', [(18, 15), (19, 16)])
def test_ns_transverse_flux_matches_cartesian_rotation(cuda, nx, ny):
    cp, CudaFourier, _, _ = cuda
    s = FourierSpace(nx, ny, 2.4, 1.7)
    cpu, gpu = FourierModel(s, .1), CudaFourier(s, .1)
    full = s.velocity(*np.random.default_rng(297).normal(size=(2, *s.shape)))
    full[:, 0, 0] = [.2, -.3]
    expected = cpu.cartesian_nonlinear(full)
    z = cpu.basis.compress(full)
    resident = cp.asarray(z)
    actual = gpu.nonlinear(resident)
    np.testing.assert_array_equal(resident.get(), z)
    np.testing.assert_allclose(actual.get(), expected, atol=4e-14, rtol=0.)
    np.testing.assert_array_equal(actual[:, 0, 0].get(), 0.)
    assert not np.any(actual.get()[:, ~s.mask])
    p = gpu.solve(actual, mass=1., viscosity=.01).pressure.get()
    np.testing.assert_allclose(p, -s.divergence(expected)*s.inverse_k2, atol=4e-14, rtol=0.)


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
    assert z.shape == (2, 1, *s.spectral_shape)
    for scale, col in zip((1., 3.), model.solve_columns([z, 3*z], mass=1., viscosity=.002), strict=True):
        assert col.pressure.size == 0
        assert col.divergence_inf < 1e-13
        expected = scale*z.get()/(1+.002*np.array([1., 1.5])[:, None, None, None]*s.k2)
        np.testing.assert_allclose(col.velocity.get(), expected, atol=1e-14)
    invalid = z.copy()
    invalid[1,0,1,0] += 1j
    with pytest.raises(ValueError, match='real'):
        model.solve_columns([z, invalid], mass=1., viscosity=.002)
    full = cp.asarray(s.to_spectral(np.array([[u, v], b])))
    with pytest.raises(ValueError, match='layouts'):
        model.combine((1., full), (1., z))
    bad = full.copy()
    bad[1,0] += cp.asarray(s.to_spectral(np.cos(s.x)))
    with pytest.raises(RuntimeError, match='divergence'):
        model.solve_vector_columns([full, bad], mass=1., viscosity=.002)
    # Inspect the full-grid maximum when the deliberately divergent RHS is accepted.
    relaxed = CudaFourierMHD(s, .02, .03, tolerance=1.)
    measured = relaxed.solve_vector_columns([full, bad], mass=1., viscosity=.002)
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
    cpu = FourierMHD(space, .02, .03)
    coords = cpu.basis.compress(space.project(z))
    got = model.nonlinear(cp.asarray(coords)).get()
    expected = cpu.nonlinear(coords)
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


def test_forced_four_means_and_reused_cartesian_load_buffer(cuda):
    cp, _, _, Forced = cuda
    s = FourierSpace(21, 18, 2., 3.)
    fields = np.broadcast_to(np.array([[.1, -.3], [.7, -.25]])[..., None, None], (2, 2, *s.shape))
    initial = MHDState(0., *fields[0], magnetic=fields[1])
    source = s.to_spectral(2*fields)
    buf = cp.asarray(source)
    gpu = Forced(s, .001, .004, drag=.1, force=lambda t: buf)
    resident = gpu.upload_state(initial)
    z = gpu.vector(resident)
    assert z.shape == (2, 1, *s.spectral_shape)
    np.testing.assert_allclose(z[:, 0, 0, 0].get(), [.1-.3j, .7-.25j], atol=2e-15)
    cpu = ForcedFourierMHD(s, .001, .004, drag=.1, force=source)
    assert gpu.diagnostics(resident) == pytest.approx(cpu.diagnostics(initial), abs=1e-13)
    buf[1, 0, 0, 1] = 1.
    with pytest.raises(ValueError, match='divergence'):
        gpu.diagnostics(resident)
    with pytest.raises(ValueError, match='divergence'):
        Forced(s, .001, .004, force=buf)
    with pytest.raises(ValueError, match='divergence'):
        gpu.upload_state(MHDState(0., np.sin(np.pi*s.x), initial.v, magnetic=fields[1]))


def _mhd_stage_grids():
    from os import getenv

    grids = [(30, 31)]
    if getenv('FOURIER_LARGE') == '1':
        grids.extend([(2048, 2050), (4096, 4096)])
    return grids


@pytest.mark.parametrize('nx,ny', _mhd_stage_grids())
def test_mhd_stage_band_and_tiles_against_full_grid(cuda, monkeypatch, nx, ny):
    """Compare a resident step with the same grid and all history planes retained."""
    cp, _, CudaFourierMHD, _ = cuda
    from solver_gpu.fourier import _nonlinear, _stage_ops

    space = FourierSpace(nx, ny)
    kx, ky = (nx-1)//3, (ny-1)//3
    # Scale diffusion and dt so both advection and damping act at the cutoff.
    model = CudaFourierMHD(space, .01/kx, .018/kx)
    means = [.11-.06j, -.04+.08j]
    z = cp.zeros((2, 1, *space.spectral_shape), dtype=cp.complex128)
    z[:, 0, 0, 0] = cp.asarray(means)
    # Both ends of the compact y history, in the last retained x column.
    z[:, 0, ky, kx] = cp.asarray([.015+.02j, -.006+.013j])
    z[:, 0, -ky, kx] = cp.asarray([-.011+.007j, .008-.017j])
    z[:, 0, 1, 1] = cp.asarray([.012-.021j, -.009-.004j])
    initial = model.state(0., z, r=.017)
    scheme = SDIRK3MRSAV(1000.)
    dt = .02/kx

    if nx == 30:
        # Fast coverage even without the opt-in production-sized grids.
        monkeypatch.setattr(_stage_ops, '_MHD_STAGE_POINTS', 0)
        monkeypatch.setattr(_nonlinear, '_MHD_TILE_ROWS', 7)
    else:
        # Leave the real thresholds untouched. The rectangle tiles only,
        # including a two-row tail. The square also compacts stage histories.
        assert nx*ny >= _nonlinear._MHD_TILE_POINTS
        assert _stage_ops._large_mhd(model) == (nx == 4096)
    got = scheme.step(model, initial, dt)

    monkeypatch.setattr(_stage_ops, '_MHD_STAGE_POINTS', nx*ny+1)
    monkeypatch.setattr(_nonlinear, '_MHD_TILE_POINTS', nx*ny+1)
    reference = scheme.step(model, initial, dt)
    final = model.vector(got.state)
    np.testing.assert_allclose(final[:, 0, 0, 0].get(), means, rtol=0., atol=2e-14)
    # Only transfer reductions and the four means, even on the largest grid.
    assert float(cp.max(cp.abs(final-model.vector(reference.state)))) < 2e-13
    assert float(cp.max(cp.abs(got.embedded_velocity-reference.embedded_velocity))) < 2e-13
    assert got.state.r == pytest.approx(reference.state.r, rel=0., abs=2e-13)
    assert len(got.stages) == 4
    for actual, expected in zip(got.stages, reference.stages, strict=True):
        assert actual.corrections == pytest.approx(expected.corrections, rel=0., abs=2e-13)
        assert max(actual.residual, actual.scalar_residual, actual.continuity_residual,
                   actual.divergence_inf) < 2e-11
