"""Physical-unit checks for the unforced, wall-bounded tearing problem."""
import numpy as np
from numpy.polynomial.legendre import legder, legfit, leggauss, legval
import pytest

from solver.fourier_legendre import ChannelSpace
from solver.fourier_legendre.tearing import TearingModel
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


K = .6
LENGTH = 2*np.pi/K
DIFFUSIVITY = 2.8e-4


def test_tearing_rejects_the_physical_wavenumber_on_the_rescaled_domain() -> None:
    with pytest.raises(ValueError):
        TearingModel(ChannelSpace(4, 10, K))


def test_tearing_initial_flux_mean_and_two_asymmetric_harmonics() -> None:
    model = TearingModel(ChannelSpace(4, 96, 2.4))
    start = model.initial()
    assert start.t == start.r == 0.
    assert not model.vector(start).reshape(model.space.shape)[0].any()
    assert not model.force(0.).any()
    x = LENGTH*np.arange(19)/19
    y = np.array([-4., -3.5, -1., 0., 1., 3.5, 4.])
    flux = model.flux(start, x, y)
    # At |y| = 3.5 the wall cutoff is exactly 1/2. Test the small sine
    # separately so the error of projecting the mean cannot conceal its loss.
    profile = np.array([0., .5, 1., 1., 1., .5, 0.])/np.cosh(y)**2
    harmonics = np.fft.rfft(flux, axis=0)/len(x)
    np.testing.assert_allclose(harmonics[0], 3*np.sqrt(3)/4*profile, atol=2.e-6, rtol=0.)
    np.testing.assert_allclose(2*harmonics[1], 1.e-3*profile, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(2*harmonics[2], -1j*1.e-6*profile, atol=2.e-12, rtol=0.)
    assert np.max(np.abs(harmonics[3:])) < 1.e-13


def test_tearing_physical_walls_flux_and_both_divergences() -> None:
    model = TearingModel(ChannelSpace(4, 10, 2.4))
    q = np.random.default_rng(50).normal(size=model.size)
    state = model.state(0., q/np.linalg.norm(q))
    x = .07+LENGTH*np.arange(23)/23
    walls = np.array([-4., 4.])
    u, w, _, by, _, _ = model.physical_fields(state, x, walls)
    np.testing.assert_allclose([u, w, by, model.flux(state, x, walls)], 0., atol=1.e-12)

    # Differentiate independently on an off-grid tensor product in physical units.
    z, weights = leggauss(21)
    u, w, bx, by, _, _ = model.physical_fields(state, x, 4*z)
    np.testing.assert_allclose(4*bx@weights, 0., atol=1.e-12)
    wave = 2*np.pi*np.fft.fftfreq(len(x), d=LENGTH/len(x))
    for axial, normal in ((u, w), (bx, by)):
        dx = np.fft.ifft(1j*wave[:, None]*np.fft.fft(axial, axis=0), axis=0)
        dz = legval(z, legder(legfit(z, normal.T, model.space.n+3)))
        np.testing.assert_allclose(dx+dz/4, 0., atol=2.e-12)


def test_tearing_mean_shear_and_magnetic_flux_diffuse_in_physical_time() -> None:
    # u = (cos(pi*y/8),0), A = cos(pi*y/8). Lorentz force is a pure
    # pressure gradient and both fields decay with the same physical rate.
    model = TearingModel(ChannelSpace(3, 20, 2.4))
    k = np.pi/8
    y0 = 4*model.z
    initial = model.state(0., model.project(4*np.cos(k*y0), 0., 4*k*np.sin(k*y0), 0.))
    run = integrate(model, SDIRK3MRSAV(gamma=1000.), initial, [.5, 1., 1.5])
    assert run.status == 'complete', run.error
    x, y = np.array([.13]), np.linspace(-4., 4., 37)
    decay = np.exp(-DIFFUSIVITY*k*k*3.)
    a = decay*np.cos(k*y)[None, :]
    bx = decay*k*np.sin(k*y)[None, :]
    zero = np.zeros_like(a)
    np.testing.assert_allclose(model.flux(run.final, x, y), a, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(model.physical_fields(run.final, x, y),
                               [a, zero, bx, zero, bx, k*k*a], atol=2.e-11, rtol=0.)
    energy = 2*LENGTH*(1+k*k)*decay**2
    diag = run.diagnostics[-1]
    assert diag['total_energy_integral'] == pytest.approx(energy, rel=2.e-12)
    assert diag['total_dissipation_integral'] == pytest.approx(2*DIFFUSIVITY*k*k*energy, rel=2.e-12)


def test_tearing_primitive_advection_lorentz_force_and_induction_exchange() -> None:
    # Physical stream function f(y) cos(kx) and magnetic flux g(y)(1+sin(kx)).
    # Derivatives below are with respect to y, the unscaled coordinate.
    model = TearingModel(ChannelSpace(4, 12, 2.4))
    theta, z = K*4*model.x, model.z
    sine, cosine = np.sin(theta), np.cos(theta)
    g = 1-z*z
    f = z*g**2
    fy, fyy = g*(1-5*z*z)/4, z*(5*z*z-3)/4
    u, w = fy*cosine, K*f*sine
    bx, by = z/2*(1+sine), K*g*cosine
    j = (1+sine)/8+K*K*g*sine
    q = model.project(4*u, 4*w, 4*bx, 4*by)
    nonlinear = model.nonlinear(q)

    # Compare to (u dot grad)u - J grad A, independently of rotational form.
    adv_x = K*(f*fyy-fy**2)*sine*cosine
    adv_y = K*K*f*fy
    momentum = model.project(4*(adv_x-j*by), 4*(adv_y+j*bx), 0., 0.)
    half = model.size//2
    np.testing.assert_allclose(nonlinear[:half], momentum[:half], atol=2.e-13, rtol=0.)
    x, y = 4*model.space.x, 4*model.space.quadrature[0]
    induction = model.flux(model.state(0., nonlinear), x, y)
    np.testing.assert_allclose(induction, u*by-w*bx, atol=2.e-13, rtol=0.)

    # Each field does nonzero work. Their sum vanishes with no driving.
    power = 4*LENGTH*(j*(u*by-w*bx)).mean(axis=0)@model.space.quadrature[1]
    assert abs(power) > 1.e-3
    work = (q*nonlinear).reshape(2, -1).sum(axis=1)
    np.testing.assert_allclose(work, [-power, power], atol=2.e-13, rtol=0.)
