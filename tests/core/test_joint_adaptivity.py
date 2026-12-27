"""Joint velocity/scalar control, including independent component histories."""
from dataclasses import replace

import numpy as np
import pytest

from solver.adaptivity import IController, PIController, ScalarAmplitudeControl, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from tests.references.ode import DefectScheme, ODEModel, State


@pytest.mark.parametrize('controller_class', [IController, PIController])
@pytest.mark.parametrize('scalar_order', [2, 1])
def test_joint_acceptance_orders_and_pi_history(controller_class, scalar_order):
    model = ODEModel()
    controller = controller_class(atol=1e-3, rtol=0., max_step=.2)
    scalar = ScalarErrorControl(atol=1e-3, gamma=2., estimator_order=scalar_order)
    result = integrate_adaptive(model, DefectScheme(), State(0., model.exact(0.)),
                                .25, .2, controller=controller, scalar_control=scalar)
    assert result.status == 'complete', result.error
    assert any(not a['accepted'] for a in result.attempts)
    old_u = old_r = None
    r = 0.
    for a in result.attempts:
        h = a['step']
        defect = (r+h*h)/(1+2*h)-np.exp(-2*h)*r
        assert a['scalar_defect'] == pytest.approx(defect)
        assert a['error_r'] == pytest.approx(abs(defect)/scalar.atol)
        assert a['error'] == max(a['error_u'], a['error_r'])
        assert a['accepted'] == (a['error'] <= 1)
        if old_r is None:
            assert np.isnan(a['previous_accepted_error_r'])
        else:
            assert a['previous_accepted_error_u'] == old_u
            assert a['previous_accepted_error_r'] == old_r
        if a['accepted']:
            expected = min(controller.accepted_factor(a['error_u'], old_u),
                           replace(controller, estimator_order=scalar_order).accepted_factor(
                               a['error_r'], old_r))
            old_u, old_r = a['error_u'], a['error_r']
            r = (r+h*h)/(1+2*h)
        else:
            expected = min(.8, IController.accepted_factor(controller, a['error_u'], None),
                           IController.accepted_factor(replace(controller, estimator_order=scalar_order),
                                                       a['error_r'], None))
        assert a['factor'] == pytest.approx(expected)
    np.testing.assert_allclose(result.final.velocity, model.exact(.25), atol=1e-14)
    assert result.final.r == pytest.approx(r)


def test_scalar_controls_local_defect_not_propagated_old_error():
    model = ODEModel()
    initial = State(0., model.exact(0.), .3)
    scalar = ScalarErrorControl(atol=.01, gamma=2.)
    result = integrate_adaptive(model, DefectScheme(), initial, .01, .01,
                                controller=IController(atol=1., rtol=0.),
                                scalar_control=scalar)
    assert result.status == 'complete'
    assert result.attempts[0]['accepted']
    assert abs(result.final.r) > scalar.atol
    assert result.attempts[0]['scalar_defect'] == pytest.approx(
        result.final.r-np.exp(-.02)*initial.r)


@pytest.mark.parametrize('scalar_order', [2, 1])
@pytest.mark.parametrize('forced_floor', [False, True])
def test_scalar_amplitude_rejects_an_endpoint_that_local_defect_would_accept(forced_floor, scalar_order):
    model = ODEModel()
    initial = State(0., model.exact(0.), .005)
    # For h=.1 this gives r_trial=.0125 but a local defect below .01.
    # Keep the first step nonterminal so the retry has a distinct natural node.
    accepted = []
    controller = IController(atol=1., rtol=0., max_step=float('inf'),
                             min_step=.1 if forced_floor else 1e-10, max_rejections=12)
    result = integrate_adaptive(model, DefectScheme(), initial, .11, .1,
                                controller=controller,
                                min_step_policy='force' if forced_floor else 'fail',
                                scalar_control=ScalarAmplitudeControl(.01, estimator_order=scalar_order),
                                on_accept=accepted.append)
    rejected = result.attempts[0]
    assert rejected['trial_r'] == pytest.approx(.0125)
    assert rejected['error_u'] < 1
    assert rejected['error_r'] == pytest.approx(1.25)
    field_factor = IController.accepted_factor(controller, rejected['error_u'], None)
    scalar_factor = .9*rejected['error_r']**(-1/scalar_order)
    assert rejected['factor'] == pytest.approx(min(.8, field_factor, scalar_factor))
    assert not rejected['accepted']
    if forced_floor:
        assert result.status == 'failed' and result.final.t == 0.
        assert not accepted
        return
    assert result.status == 'complete', result.error
    retry = result.attempts[1]
    assert retry['accepted']
    assert retry['t'] == rejected['t'] == 0.
    assert retry['step'] == pytest.approx(rejected['step']*rejected['factor'])
    assert retry['step'] < .1
    assert np.isnan(retry['previous_accepted_error_r'])
    assert all(abs(s.r) <= .01 for s in accepted)
    assert result.continuation.previous_r == result.attempts[-1]['error_r']


@pytest.mark.parametrize('controller_class', [IController, PIController])
@pytest.mark.parametrize('order', [1, 2, 3])
def test_controller_factor_uses_its_configured_order(controller_class, order):
    controller = controller_class(atol=.1, rtol=.1, estimator_order=order)
    error, previous = .8, .25
    current_i = .9*error**(-1/order)
    assert controller.accepted_factor(error, None) == pytest.approx(
        np.clip(current_i, controller.min_factor, controller.max_factor))
    expected = current_i if controller_class is IController else (
        .9*error**(-.7/order)*previous**(.4/order))
    assert controller.accepted_factor(error, previous) == pytest.approx(
        np.clip(expected, controller.min_factor, controller.max_factor))
    assert controller.accepted_factor(0., None) == controller.max_factor


def test_scalar_controls_own_validated_estimator_order():
    assert ScalarErrorControl(.1, 1.).estimator_order == 2
    assert ScalarAmplitudeControl(.1).estimator_order == 2
    assert ScalarErrorControl(.1, 1., estimator_order=3).estimator_order == 3
    assert ScalarAmplitudeControl(.1, estimator_order=1).estimator_order == 1
    assert IController(estimator_order=1).accepted_factor(.8, None) == pytest.approx(.9/.8)
    factories = (
        lambda order: ScalarErrorControl(.1, 1., estimator_order=order),
        lambda order: ScalarAmplitudeControl(.1, estimator_order=order),
        lambda order: IController(estimator_order=order),
        lambda order: PIController(estimator_order=order),
    )
    for invalid in (0, -1, True, 1., None):
        for factory in factories:
            with pytest.raises(ValueError, match='estimator order'):
                factory(invalid)


def test_mrsav_scalar_local_defect_has_quadratic_scaling():
    model = ODEModel()
    initial = State(0., model.exact(0.))
    scalar = ScalarErrorControl(atol=1., gamma=1.)
    errors = [abs(scalar.defect(initial.r, SDIRK3MRSAV().step(model, initial, h).state.r, h))
              for h in (.02, .01, .005)]
    assert min(np.log2(np.asarray(errors[:-1])/errors[1:])) > 1.9


@pytest.mark.parametrize('atol,gamma', [(0., 1.), (-1., 1.), (1., -1.), (np.inf, 1.)])
def test_invalid_scalar_controls(atol, gamma):
    with pytest.raises(ValueError, match='scalar error controls'):
        ScalarErrorControl(atol=atol, gamma=gamma)
