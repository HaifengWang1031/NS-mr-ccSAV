import numpy as np
import pytest

from solver.fourier import FourierModel, FourierSpace


def test_transverse_convection_matches_nonwrapping_advective_convolution():
    s = FourierSpace(18, 15, lx=np.pi, ly=2*np.pi)
    model = FourierModel(s, .1)
    # Real field with both means, a conjugate pair on kx=0 and cutoff-edge waves.
    modes = {(0, 0): np.array([.3, -.5])}
    for i, j, amplitude in ((5, 4, .02j), (4, 3, .03), (0, 4, -.05j), (2, -3, .04+.01j)):
        modes[i, j] = amplitude*np.array([-j, 2*i])
        modes[-i, -j] = modes[i, j].conj()
    full = np.zeros((2, *s.spectral_shape), complex)
    expected = np.zeros_like(full)
    for (i, j), u in modes.items():
        if i >= 0:
            full[:, j, i] = u
        # Differentiate the second factor only, without reducing sums modulo the grid.
        for (p, q), v in modes.items():
            if 0 <= i+p < 6 and abs(j+q) < 5:
                expected[:, j+q, i+p] += 1j*(2*p*u[0]+q*u[1])*v

    z = model.basis.compress(full)
    before = z.copy()
    actual = model.nonlinear(z)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-15)
    np.testing.assert_array_equal(actual[:, 0, 0], 0.)
    np.testing.assert_array_equal(z, before)
    assert not np.any(actual[:, ~s.mask])
    assert abs(s.inner(actual, full)) < 1e-14
    pressure = model.solve(actual, mass=1., viscosity=.04).pressure
    assert np.max(np.abs(pressure)) > .001
    np.testing.assert_allclose(pressure, -s.divergence(expected)*s.inverse_k2, rtol=0., atol=2e-15)
    z[0, 0, 6] = 1.
    with pytest.raises(ValueError, match='band'):
        model.nonlinear(z)


def test_nonlinear_matches_analytic_product_is_unprojected_and_energy_skew():
    s = FourierSpace(24, 21)
    model = FourierModel(s, .1)
    x, y = s.x, s.y
    # psi=sin(x)sin(y)+.2 sin(2x)sin(y); this has a nonzero projected convection.
    u = (np.sin(x)+.2*np.sin(2*x))*np.cos(y)
    v = -(np.cos(x)+.4*np.cos(2*x))*np.sin(y)
    ux = (np.cos(x)+.4*np.cos(2*x))*np.cos(y)
    uy = -(np.sin(x)+.2*np.sin(2*x))*np.sin(y)
    vx = (np.sin(x)+.8*np.sin(2*x))*np.sin(y)
    vy = -(np.cos(x)+.4*np.cos(2*x))*np.cos(y)
    z = s.velocity(u, v)
    before = z.copy()
    convection = model.cartesian_nonlinear(z)
    np.testing.assert_allclose(convection, s.velocity(u*ux+v*uy, u*vx+v*vy, project=False), atol=1e-14)
    momentum = model.stage_momentum()
    packed = model.basis.compress(z)
    stage_load = momentum.nonlinear(packed)
    np.testing.assert_allclose(stage_load, convection, rtol=0., atol=1e-14)
    assert momentum.pair(stage_load, packed) == pytest.approx(0., abs=2e-13)
    np.testing.assert_array_equal(z, before)
    assert model.inner(z, convection) == pytest.approx(0., abs=2e-13)
    assert model.max_abs(s.project(convection)) > .001
    assert model.max_abs(s.divergence(convection)) > .001
    # Highest retained inputs: output matches a much wider-grid product, detecting
    # low-mode aliases that filtering only full-band product outputs would retain.
    wide = FourierSpace(72, 63)
    a, b = s.x, s.y
    high = s.velocity(np.sin(7*a)*np.cos(6*b), -7/6*np.cos(7*a)*np.sin(6*b))
    exact = FourierModel(wide, .1).cartesian_nonlinear(wide.velocity(
        np.sin(7*wide.x)*np.cos(6*wide.y), -7/6*np.cos(7*wide.x)*np.sin(6*wide.y)))
    # Product only has modes 0 and +/-14 or +/-12; all nonzero outputs are cut here.
    np.testing.assert_allclose(model.cartesian_nonlinear(high), 0, atol=2e-14)
    assert np.max(np.abs(exact)) > .01
    w, wx = u+np.cos(3*x), ux-3*np.sin(3*x)
    arbitrary = s.velocity(w, v, project=False)
    div = wx+vy
    expected = s.velocity(w*wx+v*uy+.5*w*div, w*vx+v*vy+.5*v*div, project=False)
    actual = model.cartesian_nonlinear(arbitrary)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert abs(model.inner(arbitrary, actual)) < 5e-13


def test_real_state_stage_and_physical_diagnostics():
    s = FourierSpace(19, 16)
    model = FourierModel(s, .1)
    z = s.velocity(np.sin(s.y)+.2, np.cos(s.x)-.1)
    state = model.state(0., z, .3)
    assert state.u.shape == state.v.shape == s.shape
    assert not np.iscomplexobj(state.u)
    packed = model.vector(state)
    assert packed.shape == model.zero_velocity().shape == (1, *s.spectral_shape)
    assert packed[0, 0, 0] == pytest.approx(.2-.1j)
    np.testing.assert_allclose(model.basis.expand(packed), z, atol=1e-14)
    restored = model.state(0., packed, .3)
    np.testing.assert_allclose([restored.u, restored.v], [state.u, state.v], atol=1e-14)
    with pytest.raises(ValueError, match='divergence'):
        model.state(0., s.velocity(np.sin(s.x), np.cos(s.y), project=False))
    d = model.diagnostics(state)
    assert d['kinetic'] == pytest.approx(.5*s.area*np.mean(state.u**2+state.v**2))
    assert d['mean_u'] == pytest.approx(.2)
    assert d['mean_v'] == pytest.approx(-.1)
    assert d['enstrophy'] == pytest.approx(.5*d['h1_seminorm_squared'])
    p = s.to_spectral(np.sin(s.x)*np.cos(s.y))
    stage = model.stage(p, 0., 0.)
    np.testing.assert_allclose(stage.pressure, np.sin(s.x)*np.cos(s.y), atol=1e-14)
