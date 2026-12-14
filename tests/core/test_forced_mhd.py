import numpy as np
import pytest

from solver.fourier import FourierSpace
from solver.fourier.forced_mhd import ForcedFourierMHD, flux_potential, transfer_spectra
from solver.integrate import integrate
from solver.schemes.registry import make_scheme


@pytest.mark.parametrize('scheme', ['sdirk3', 'sdirk3_mrsav'])
@pytest.mark.parametrize('time_dependent', [False, True], ids=['constant', 'ramp'])
def test_forced_hyperdiffusive_shear_exact_solution(scheme, time_dependent):
    s = FourierSpace(18, 18)
    zero = np.zeros(s.shape)
    fields = np.array([[np.sin(2*s.y), zero], [np.cos(3*s.y), zero]])
    force = s.to_spectral(fields)
    model = ForcedFourierMHD(s, .01, .3, force=(lambda t: (1+t)*force) if time_dependent else force)
    initial = model.state(0., np.zeros_like(force))
    result = integrate(model, make_scheme(scheme), initial, [.005]*40)
    assert result.status == 'complete', result.error
    rates = np.array([.01*2**4+.3/2**4, .01*3**4+.3/3**4])
    amplitude = -np.expm1(-rates*.2)/rates
    if time_dependent:
        amplitude += (.2-amplitude)/rates
    expected = amplitude[:, None, None, None]*fields
    z = model.vector(result.final)
    np.testing.assert_allclose(s.to_physical(model.basis.expand(z)), expected, atol=2e-11)
    d = model.diagnostics(result.final)
    assert d['dissipation_E_small'] > 0 and d['dissipation_E_large'] > 0
    assert d['power_u'] > 0 and d['power_B'] > 0
    assert abs(result.final.r) < 1e-14
    np.testing.assert_allclose(d['dissipation'], np.sum(.5*rates*amplitude**2), atol=1e-12)
    np.testing.assert_allclose(d['potential_squared'], .25*amplitude[1]**2/9)


def test_linear_drag_damps_mean_and_forced_shears_with_matching_energy_budget():
    s = FourierSpace(18, 18)
    zero = np.zeros(s.shape)
    modes = np.array([[np.sin(2*s.y), zero], [np.cos(3*s.y), zero]])
    mean = np.broadcast_to(np.array([[.5, 0.], [-.25, 0.]])[..., None, None], modes.shape)
    force = s.to_spectral(modes)
    model = ForcedFourierMHD(s, .01, 0., drag=.1, force=lambda t: force)
    result = integrate(model, make_scheme('sdirk3'), model.state(0., s.to_spectral(mean)), [.00125]*160)
    assert result.status == 'complete', result.error
    rates = np.array([.26, .91])  # μ + νk⁴ at k=2 and 3.
    amplitude = -np.expm1(-rates*.2)/rates
    expected = mean*np.exp(-.1*.2)+amplitude[:, None, None, None]*modes
    z = model.vector(result.final)
    np.testing.assert_allclose(s.to_physical(model.basis.expand(z)), expected, atol=2e-11, rtol=0)

    d = result.diagnostics[-1]
    drag_loss = .1*np.mean(np.sum(expected**2, axis=(0, 1)))
    hyper_loss = .5*np.dot([.16, .81], amplitude**2)
    np.testing.assert_allclose(d['dissipation_E_drag'], drag_loss, atol=2e-12, rtol=0)
    np.testing.assert_allclose(d['dissipation'], drag_loss+hyper_loss, atol=2e-12, rtol=0)
    spectra = transfer_spectra(model, z, t=result.final.t)
    np.testing.assert_allclose(spectra['diss_E_drag_low'][[0, -1]],
                               [.1*(.5**2+.25**2)*np.exp(-.04), drag_loss], atol=2e-12, rtol=0)
    np.testing.assert_allclose(spectra['diss_Q_drag_low'][-1], .1*amplitude[1]**2/18,
                               atol=2e-12, rtol=0)


def test_uniform_vector_forcing_and_drag_preserve_all_mean_components():
    s = FourierSpace(17, 16)
    initial = np.array([[.4, -.9], [.2, .6]])
    load = np.array([[-.3, .5], [1., -.2]])

    def uniform(values):
        return s.to_spectral(np.broadcast_to(values[..., None, None], (2, 2, *s.shape)))

    drag = .25
    model = ForcedFourierMHD(s, .01, .3, drag=drag, force=uniform(load))
    np.testing.assert_allclose(model.force(0.)[:, 0, 0, 0], [-.3+.5j, 1.-.2j], atol=1e-15, rtol=0.)
    result = integrate(model, make_scheme('sdirk3_mrsav'), model.state(0., uniform(initial)), [.005]*20)
    assert result.status == 'complete', result.error
    decay = np.exp(-drag*result.final.t)
    mean = decay*initial+(1-decay)*load/drag
    power = np.sum(mean*load, axis=1)
    energy = .5*np.sum(mean**2)
    d = result.diagnostics[-1]
    np.testing.assert_allclose([d[k] for k in ('mean_u', 'mean_v', 'mean_Bx', 'mean_By')],
                               mean.ravel(), atol=2e-11, rtol=0.)
    np.testing.assert_allclose([d['power_u'], d['power_B']], power, atol=2e-11, rtol=0.)
    np.testing.assert_allclose(d['dissipation'], 2*drag*energy, atol=2e-11, rtol=0.)
    spectra = transfer_spectra(model, model.vector(result.final), t=result.final.t)
    np.testing.assert_allclose(spectra['E_low'], energy, atol=2e-11, rtol=0.)
    np.testing.assert_allclose(spectra['power_E_low'], power.sum(), atol=2e-11, rtol=0.)
    np.testing.assert_allclose(spectra['Q_low'], 0., atol=1e-28)
    np.testing.assert_allclose(spectra['power_Q_low'], 0., atol=1e-28)


def test_guide_field_enters_induction_but_has_no_periodic_flux_potential():
    s = FourierSpace(18, 17)
    guide = .75
    zero = np.zeros(s.shape)
    fields = np.array([[np.cos(s.y), zero], [np.sin(s.y), zero+guide]])
    full = s.to_spectral(fields)
    model = ForcedFourierMHD(s, .01, .3, force=np.zeros_like(full))
    z = model.basis.compress(full)
    np.testing.assert_allclose(s.to_physical(flux_potential(s, z[1])), -np.cos(s.y), atol=1e-14)
    # The y-directed guide field differentiates both shear waves in y.
    expected = np.array([[-guide*np.cos(s.y), zero], [guide*np.sin(s.y), zero]])
    nonlinear = s.to_physical(model.basis.expand(model.nonlinear(z)))
    np.testing.assert_allclose(nonlinear, expected, atol=1e-14, rtol=0.)
    spectra = transfer_spectra(model, z)
    np.testing.assert_allclose(spectra['Pi_E'], 0., atol=1e-14)
    np.testing.assert_allclose(spectra['Pi_Q'][1:], guide/2, atol=1e-14, rtol=0.)


def test_flux_against_trigonometric_advective_reference():
    s = FourierSpace(30, 30)
    x, y = s.x, s.y
    theta, delta = x+2*y, x-y
    u, v = -2*np.sin(2*y)-2*np.sin(theta), np.sin(x)+np.sin(theta)
    bx = by = np.sin(delta)
    full = s.to_spectral(np.array([[u, v], [bx, by]]))
    model = ForcedFourierMHD(s, .01, .1, force=lambda t: np.zeros_like(full))
    z = model.basis.compress(full)
    # Analytic physical derivatives, independent of the conservative flux implementation.
    ux, uy = -2*np.cos(theta), -4*np.cos(2*y)-4*np.cos(theta)
    vx, vy = np.cos(x)+np.cos(theta), 2*np.cos(theta)
    bdx, bdy = np.cos(delta), -np.cos(delta)
    adv = np.array([[u*ux+v*uy-bx*bdx-by*bdy,
                     u*vx+v*vy-bx*bdx-by*bdy],
                    [u*bdx+v*bdy-bx*ux-by*uy,
                     u*bdx+v*bdy-bx*vx-by*vy]])
    spectra = transfer_spectra(model, z)
    a = np.cos(delta)
    np.testing.assert_allclose(s.to_physical(flux_potential(s, z[1])), a, atol=1e-14)
    for K in range(1, 5):
        low = s.to_physical(full*(s.k2 <= K*K))
        expected = np.mean(np.sum(low*adv, axis=(0, 1)))
        np.testing.assert_allclose(spectra['Pi_E'][K], expected, atol=5e-14)
        alow = s.to_physical(s.to_spectral(a)*(s.k2 <= K*K))
        np.testing.assert_allclose(spectra['Pi_Q'][K], np.mean(alow*(v-u)*np.sin(delta)), atol=5e-14)
    np.testing.assert_allclose(spectra['Pi_E'][1], .5, atol=1e-14)  # Low mode loses energy.
    reversed_flux = transfer_spectra(model, -z)
    np.testing.assert_allclose(reversed_flux['Pi_E'][1], -.5, atol=1e-14)
    assert abs(spectra['Pi_E'][-1]) < 1e-13
    assert abs(spectra['Pi_Q'][-1]) < 1e-13
    np.testing.assert_allclose(np.sum(spectra['E_u']+spectra['E_B']), .5*np.mean(u*u+v*v+bx*bx+by*by))


def test_damping_zero_mode_and_load_validation():
    s = FourierSpace(12, 12)
    zero = np.zeros((2, 2, *s.spectral_shape), complex)
    model = ForcedFourierMHD(s, .01, .1, force=lambda t: zero)
    z = np.zeros((2, 1, *s.spectral_shape), complex)
    z[..., 0, 0] = 1+1j
    np.testing.assert_array_equal(model.solve(z, mass=1, viscosity=.1).velocity, z)
    with pytest.raises(ValueError):
        ForcedFourierMHD(s, .01, -1, force=lambda t: zero)
    bad = s.to_spectral(np.ones((2, 2, *s.shape))*np.sin(s.x))
    model = ForcedFourierMHD(s, .01, .1, force=lambda t: bad)
    with pytest.raises(ValueError, match='divergence'):
        model.force(0)


def test_constant_forcing_is_validated_and_owned_by_the_model():
    s = FourierSpace(12, 12)
    force = s.to_spectral(np.array([[np.sin(s.y), np.zeros(s.shape)],
                                    [np.zeros(s.shape), np.cos(s.x)]]))
    model = ForcedFourierMHD(s, .01, .1, force=force)
    expected = model.basis.compress(force)
    force.fill(0.)
    np.testing.assert_array_equal(model.force(1.), expected)
    assert not model.force(1.).flags.writeable

    # A mutable callback is still checked on every call, even if it reuses its buffer.
    model = ForcedFourierMHD(s, .01, .1, force=lambda t: force)
    model.force(0.)
    force[1, 0, 0, 1] = 1.
    with pytest.raises(ValueError, match='divergence'):
        model.force(1.)
    with pytest.raises(ValueError, match='divergence'):
        ForcedFourierMHD(s, .01, .1, force=force)
