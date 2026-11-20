from dataclasses import replace

import numpy as np
import pytest

from solver.adaptivity import IController, integrate_adaptive
from solver.core import Trial
from solver.fourier import FourierMHD, FourierSpace, MHDState
from solver.fourier.forced_mhd import ForcedFourierMHD
from solver.integrate import integrate
from solver.model import Model
from solver.schemes.registry import SCHEMES, make_scheme, scheme_info
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


@pytest.mark.parametrize('name', SCHEMES)
@pytest.mark.parametrize('forced', [False, True], ids=['resistive', 'hyperdiffusive'])
def test_all_registered_schemes_preserve_the_pressure_free_mhd_rest_state(name, forced):
    space = FourierSpace(8, 8)
    zero = np.zeros((2, 2, *space.spectral_shape), dtype=complex)
    model = (ForcedFourierMHD(space, .1, .2, force=lambda t: zero) if forced else
             FourierMHD(space, .1, .2))
    initial = model.state(0., zero)
    result = integrate(model, make_scheme(name), initial, [.01, .02])
    assert result.status == 'complete', result.error
    assert result.final.t == .03 and result.final.r == 0.
    np.testing.assert_array_equal(model.vector(result.final), zero)
    assert len(result.final_stages) == scheme_info(name).n_stages
    for stage in result.final_stages:
        assert stage.pressure.size == 0 and model.max_abs(stage.pressure) == 0.
        assert stage.residual == 0. and stage.divergence_inf == 0.
    np.testing.assert_array_equal(model.vector(initial), zero)


def test_default_adaptive_fourier_dispatch_preserves_public_overrides() -> None:
    class WithSignalRate(FourierMHD):
        def diagnostics(self, state: MHDState) -> dict[str, float]:
            return {**super().diagnostics(state), 'test_signal_rate': 1.}

    class WithScalarIncrement(SDIRK3MRSAV):
        def step(self, model: Model, state: MHDState, dt: float) -> Trial:
            trial = super().step(model, state, dt)
            trial.state = replace(trial.state, r=state.r+dt)
            return trial

    space = FourierSpace(8, 8)
    model = WithSignalRate(space, .1, .2)
    initial = model.state(0., np.zeros((2, 2, *space.spectral_shape), dtype=complex))
    result = integrate_adaptive(model, WithScalarIncrement(), initial, .03, .02,
                                controller=IController(max_step=.02),
                                cfl_control=(.5, lambda row: row['test_signal_rate']))
    assert result.status == 'complete', result.error
    assert result.final.r == pytest.approx(.03)
    np.testing.assert_allclose([a['cfl'] for a in result.attempts], [.02, .01])


def test_projected_mhd_flux_and_joint_energy_pairing():
    s = FourierSpace(20, 19)
    model = FourierMHD(s, .02, .03)
    # Specify the analytic low-mode fields directly, not via the task's IC builder.
    fields = np.array([[-np.sin(s.y), np.sin(s.x)],
                       [-np.sin(s.y), np.sin(2*s.x)]])
    initial = model.state(0., s.to_spectral(fields))
    nonlinear = s.to_physical(model.nonlinear(model.vector(initial)))
    # Differentiate the exact low modes in (7) and remove the gradient analytically.
    x, y = s.x, s.y
    expected = np.array([
        [-.6*np.sin(2*x)*np.cos(y), 1.2*np.cos(2*x)*np.sin(y)],
        [(np.sin(2*x)-np.sin(x))*np.cos(y), (np.cos(x)-2*np.cos(2*x))*np.sin(y)],
    ])
    np.testing.assert_allclose(nonlinear, expected, atol=5e-14)
    np.testing.assert_allclose(
        [model.diagnostics(initial)[key] for key in ('kinetic', 'magnetic', 'dissipation')],
        [.5, .5, .02+2.5*.03], atol=1e-14)
    random = np.random.default_rng(223).normal(size=(2, 2, *s.shape))
    z = s.project(s.to_spectral(random))
    n = model.nonlinear(z)
    assert not np.any(n[..., ~s.mask])
    assert model.physical_divergence_inf(n) < 1e-12
    assert abs(model.inner(n, z)) < 1e-12
    with pytest.raises(RuntimeError, match='divergence'):
        model.solve(s.to_spectral(random), mass=1., viscosity=.01)


def test_shifted_batch_preserves_each_rhs_and_its_full_grid_divergence():
    s = FourierSpace(20, 19)
    tolerance = 1e-4
    model = FourierMHD(s, .02, .03, tolerance=tolerance)
    zero = np.zeros(s.shape)
    longitudinal = tolerance/4*np.sin(2*s.x)
    load = np.array([[np.sin(s.y), zero], [longitudinal, np.cos(2*s.x)]])
    first = s.to_spectral(load)
    # The scheme supplies viscosity = nu * shift; the physical shift is 0.4.
    factors = np.array([1/(2+.4*.02), 1/(2+.4*.03*4)])
    expected = factors[:, None, None, None]*load
    responses = model.solve_columns([first, 3*first], mass=2., viscosity=.4*model.nu)
    for scale, response in zip((1., 3.), responses, strict=True):
        np.testing.assert_allclose(s.to_physical(response.velocity), scale*expected, rtol=0., atol=1e-14)
        assert response.divergence_inf == pytest.approx(scale*2*factors[1]*tolerance/4, rel=1e-10)

    # Same loads at distinct exact shifts, including revisiting the old one.
    for mass, shift in ((2., .6), (3., .4), (2., .4)):
        known = np.array([1/(mass+shift*.02), 1/(mass+shift*.03*4)])
        response = model.solve_columns([first, 3*first], mass=mass, viscosity=shift*model.nu)[1]
        np.testing.assert_allclose(s.to_physical(response.velocity),
                                   3*known[:, None, None, None]*load, rtol=0., atol=1e-14)

    second = first.copy()
    second[1, 0] *= 10.
    with pytest.raises(RuntimeError, match='divergence'):
        model.solve_columns([first, second], mass=2., viscosity=.4*model.nu)


@pytest.mark.parametrize('name', ('sdirk3', 'sdirk3_mrsav'))
def test_exact_independently_diffusing_periodic_shears(name):
    s = FourierSpace(17, 16)
    model = FourierMHD(s, .2, .07)
    u, bx = np.sin(s.y), np.cos(2*s.y)
    zero = np.zeros(s.shape)
    initial = model.state(0., s.to_spectral(np.array([[u, zero], [bx, zero]])))
    result = integrate(model, make_scheme(name), initial, [.01]*16)
    assert result.status == 'complete', result.error
    t = result.final.t
    np.testing.assert_allclose(result.final.u, np.exp(-.2*t)*u, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.final.magnetic[0], np.exp(-4*.07*t)*bx, rtol=0, atol=1e-10)
    assert abs(result.final.r) < 1e-14
    assert all(stage.pressure.size == 0 for stage in result.final_stages)
