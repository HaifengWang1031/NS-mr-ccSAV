"""Analytic walls, mean flux and solenoidality away from assembly nodes."""
import numpy as np
from numpy.polynomial.legendre import legder, legval
import pytest

from solver.fourier_legendre.space import ChannelSpace


def test_stream_modes_mean_flow_and_prescribed_flux():
    space = ChannelSpace(5, 9, 1.3)
    z = np.linspace(-1., 1., 47)
    x = np.linspace(0., space.length, 27)
    for magnetic in (False, True):
        for k in (0, 1, 5):
            axial, potential, _ = space.raw(magnetic, k)
            if not magnetic:
                assert np.max(abs(legval([-1., 1.], axial))) < 3.e-14
            assert np.max(abs(legval([-1., 1.], potential))) < 3.e-14
            transverse = (1 if magnetic else -1)*1j*k*space.kappa*potential
            div = 1j*k*space.kappa*legval(z, axial)+legval(z, legder(transverse))
            scale = 1+k*space.kappa*np.max(abs(legval(z, axial)))
            assert np.max(abs(div)) < 32*np.finfo(float).eps*scale
    # Unit pressure gradient, nu=1, u=(1-z²)/2. The mean mode must carry flux.
    mean = space.raw(False, 0)[0][:, 0]/3
    np.testing.assert_allclose(legval(z, mean), (1-z*z)/2, atol=1.e-15)
    assert 2*mean[0] == pytest.approx(2/3)
    a, bx, bz = space.background(x, z, .7)
    np.testing.assert_allclose(bz[:, -1], .7*np.cos(space.kappa*x), atol=1.e-15)
    np.testing.assert_array_equal(a[:, 0], a[:, -1])
    assert np.max(abs(bx[:, 0])) > .3


def test_energy_modes_and_two_shifted_columns_against_direct_quadrature():
    from solver.fourier_legendre.modes import Diagonal, Modes
    from numpy.polynomial.legendre import leggauss, legvander

    s = ChannelSpace(4, 11, 1.2)
    weight, ratio = 3.7, 9.
    modes = Modes.build(s, weight)
    op = Diagonal(s, modes, ratio)
    rhs = np.random.default_rng(32).normal(size=(2, op.size))
    z, w = leggauss(43)
    basis = legvander(z, s.n+3)
    for visc in (.0001, .005, .017):
        result, checks = op.solve(rhs, 1.3, visc, 1.e-10)
        assert checks[:, 2].all() and checks[:, 1].max() < 1.e-11
        for field in range(2):
            for k in (0, 1, 4):
                axial, p, curl = (basis@a[field, k].T for a in
                                  (modes.axial, modes.potential, modes.curl))
                m = (axial.T*w)@axial+(k*s.kappa)**2*(p.T*w)@p
                a = (curl.T*w)@curl
                matrix = (weight if field else 1.)*(1.3*m+visc*(ratio if field else 1.)*a)
                ref = np.linalg.solve(matrix, rhs.reshape(2, *s.shape)[:, field, k].T)
                np.testing.assert_allclose(result.reshape(2, *s.shape)[:, field, k], ref.T, atol=2e-12)
    # Break only the second column's magnetic cancellation, including the highest wave.
    damaged = np.zeros_like(rhs)
    damaged[1, -1] = 1.
    op.transverse[1, s.kmax, -1] *= .5
    _, checks = op.solve(damaged, 1., .001, 1.e-10)
    assert checks[:, 2].tolist() == [1., 0.]
    _, named = op.solve_checked(damaged, 1., .001, 1.e-10)
    np.testing.assert_array_equal(named.rows(np), checks)
    assert not named.worst().valid


def test_rotation_lorentz_and_induction_exchange_with_nonzero_wall_field():
    from solver.fourier_legendre.fields import Transforms
    from solver.fourier_legendre.modes import Diagonal, Modes
    from numpy.polynomial.legendre import leggauss

    s = ChannelSpace(5, 10, 1.3)
    c, m, amplitude = .75, 1.7, .6
    modes = Modes.build(s, m/c)
    op = Diagonal(s, modes, 2.)
    t = Transforms(s, modes, op, amplitude, m/c)
    x, z = s.x[:, None], s.quadrature[0][None, :]
    r, theta = 1-z*z, s.kappa*x
    u = r+0*x
    bx = t.lift[1]+(2*z+z*r)*np.cos(theta)
    bz = t.lift[2]-s.kappa*(r+r*r/4)*np.sin(theta)
    q = t.project(u, 0*u, bx, bz)
    np.testing.assert_allclose(t.sample(q)[:4], [u, 0*u, bx, bz], atol=2.e-12)
    np.testing.assert_allclose(t.magnetic_potential(q), t.lift[0]+(r+r*r/4)*np.cos(theta), atol=3e-13)
    z, weights = leggauss(60)
    r = 1-z*z
    power = m*np.pi*amplitude/(s.kappa*np.cosh(s.kappa))*np.dot(
        weights, r*(3*r+s.kappa**2*(r+r*r/4))*np.cosh(s.kappa*z))
    load = t.nonlinear(q, c, m)
    work = (q*load).reshape(2, -1).sum(axis=1)
    np.testing.assert_allclose(work, [-power, power], rtol=2.e-13)
    q = np.random.default_rng(640).normal(size=op.size)
    q /= np.linalg.norm(q)
    assert abs(q@t.nonlinear(q, c, m)) < 2.e-13
    np.testing.assert_allclose(t.evaluate(q, s.x, s.quadrature[0], modes), t.sample(q), atol=3.e-12)


@pytest.mark.parametrize('sav', [False, True])
def test_pressure_driven_poiseuille_and_weight_change(sav):
    from solver.integrate import integrate
    from solver.schemes.sdirk3 import SDIRK3
    from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
    from solver.fourier_legendre import FourierLegendreMHD

    s = ChannelSpace(4, 12)
    m = FourierLegendreMHD(s, epsilon=.05, beta=2., Q=.3, wall_amplitude=0.)
    start = m.state(0., m.project((1-m.z**2)/(2*m.nu), 0., 0., 0.))
    scheme = SDIRK3MRSAV(gamma=1.) if sav else SDIRK3()
    run = integrate(m, scheme, start, [.001, .003, .002])
    assert run.status == 'complete', run.error
    assert run.diagnostics[-1]['mean_flow_rate'] == pytest.approx(2/(3*m.nu), rel=1.e-12)
    np.testing.assert_allclose(m.vector(run.final), m.vector(start), atol=1.e-12)
    assert abs(run.final.r) < 1.e-12
    a = FourierLegendreMHD(s, epsilon=.005, beta=1., Q=.3)
    b = FourierLegendreMHD(s, epsilon=.005, beta=1., Q=.5)
    assert a.diagnostics(a.initial())['core_magnetic_energy'] == pytest.approx(.5/np.cosh(1.)**2)
    transient = integrate(a, scheme, a.initial(), [.001, .002, .003])
    assert transient.status == 'complete', transient.error
    assert transient.diagnostics[-1]['perturbation_magnetic_energy_integral'] > 0
    transferred = b.transfer(transient.final)
    with pytest.raises(ValueError, match='Incompatible'):
        b.vector(transient.final)
    np.testing.assert_allclose(a.sample(a.vector(transient.final)), b.sample(b.vector(transferred)),
                               atol=1.e-14)


def test_gradient_is_annihilated_and_off_grid_wall_traces_preserve_flux():
    from solver.fourier_legendre import FourierLegendreMHD

    s = ChannelSpace(10, 22, 1.25)
    m = FourierLegendreMHD(s, epsilon=.005, beta=.9, Q=.4, wall_amplitude=.85)
    # p=(1+z)^3*cos(3*kappa*x), periodic and nonzero on the upper wall.
    phase = 3*s.kappa*m.x
    pressure = m.load(-3*s.kappa*np.sin(phase)*(1+m.z)**3,
                      3*np.cos(phase)*(1+m.z)**2)
    assert np.linalg.norm(pressure) < 3.e-12
    v = np.random.default_rng(92).normal(size=m.size)
    v /= np.linalg.norm(v)
    x = np.linspace(.11, s.length, 71)
    u, w, _, bz, _, _ = m.evaluate(m.state(0., v), x, np.array([-1., 1.]))
    assert max(np.max(abs(u)), np.max(abs(w))) < 5.e-13
    assert np.max(abs(bz-.85*np.cos(s.kappa*x[:, None]))) < 5.e-13
    assert max(m.stage_divergences(v)) < 3.e-12
    # Check both physical energies and diffusion independently of modal weights.
    z, weights = np.polynomial.legendre.leggauss(62)
    x = np.arange(65)*s.length/65
    u, w, bx, bz, omega, current = m.evaluate(m.state(0., v), x, z)
    def integral(f):
        return s.length*f.mean(axis=0)@weights
    diag = m.diagnostics(m.state(0., v))
    assert diag['total_energy_integral'] == pytest.approx(
        .5*integral(u*u+w*w+m.weight*(bx*bx+bz*bz)), rel=1.e-12)
    assert diag['total_dissipation_integral'] == pytest.approx(
        integral(m.nu*omega**2+m.weight*m.eta*current**2), rel=1.e-12)


def test_high_order_mass_and_scaled_stiffness_from_physical_modes():
    from solver.fourier_legendre.modes import Modes

    s = ChannelSpace(3, 64)
    modes = Modes.build(s, 1.)
    norms = 2./(2*np.arange(s.n+4)+1)
    def gram(a):
        return (a*norms)@a.swapaxes(-2, -1)
    mass = gram(modes.axial)+gram(modes.potential*s.signed[None, :, None, None])
    diffusion = gram(modes.curl/np.sqrt(modes.eigenvalues[..., None]))
    assert np.max(abs(mass-np.eye(s.n))) < 1.e-12
    assert np.max(abs(diffusion-np.eye(s.n))) < 1.e-12


def test_joint_pi_rejection_and_custom_force():
    from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
    from solver.fourier_legendre import FourierLegendreMHD
    from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

    m = FourierLegendreMHD(ChannelSpace(6, 10), epsilon=.005, beta=1., Q=.5)
    scheme = SDIRK3MRSAV(gamma=1000.)
    start = m.initial()
    result = integrate_adaptive(m, scheme, start, .02, .02,
                                controller=PIController(atol=1.e-7, rtol=1.e-5, max_step=.02),
                                scalar_control=ScalarErrorControl(atol=1.e-6, gamma=1000.))
    assert result.status == 'complete', result.error
    assert result.attempts[0]['reason'] == 'error_exceeded'
    assert not result.attempts[0]['accepted']
    assert not m.vector(start).any()
    node = start
    for attempt in result.attempts:
        if attempt['accepted']:
            node = scheme.step(m, node, float(attempt['step'])).state
    np.testing.assert_allclose(m.vector(result.final), m.vector(node), atol=1.e-14, rtol=0.)
    assert result.final.r == pytest.approx(node.r, abs=1.e-14, rel=0.)
    assert m.diagnostics(node)['drive_power_integral'] > 0.
    m.force = lambda t: np.zeros(m.size)
    assert 'drive_power_integral' not in m.diagnostics(node)
