"""Reject without committing either field, then advance from the same natural node."""
import numpy as np
import pytest

from solver.adaptivity import IController, PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.registry import make_scheme
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD


@pytest.mark.parametrize('controller', [IController, PIController])
@pytest.mark.parametrize('order', [2, 3])
@pytest.mark.parametrize('sav', [False, True])
def test_first_rejection_and_magnetic_error_control(controller, order, sav) -> None:
    model = LegendreMHD(Space(10, 1.5, 1.), .02, .035, linear_solver='woodbury')
    # The velocity is initially zero. The magnetic transient must enter the error norm.
    z = np.zeros(3*model.modes)
    z[2*model.modes:2*model.modes+4] = [.02, .005, .002, -.001]
    r = .001 if sav else 0.
    initial = model.state(0., z.copy(), r)
    scheme = make_scheme(f'sdirk{order}' + ('_mrsav' if sav else ''))

    def run(limit):
        return integrate_adaptive(
            model, scheme, initial, None, .03, end_time=.03,
            controller=controller(rtol=1.e-5, atol=1.e-8, max_step=.03, estimator_order=order,
                                  max_rejections=limit),
            scalar_control=ScalarErrorControl(1.e-4, 1.) if sav else None,
        )

    failed = run(0)
    assert failed.status == 'failed' and failed.error == 'error_exceeded'
    assert failed.attempted_steps == 1 and failed.accepted_steps == 0
    assert (failed.final.t, failed.final.r, failed.times) == (0., r, [0.])
    np.testing.assert_array_equal(model.vector(failed.final), z)
    assert failed.continuation.previous_error is None
    assert failed.continuation.previous_r is None

    result = run(12)
    assert result.status == 'complete', result.error
    assert result.attempted_steps > result.accepted_steps > 0
    assert result.times[-1] == .03
    assert result.diagnostics[-1]['kinetic_energy'] > 0.
    assert all(len(group) == (2 if order == 2 else 4) for group in result.stages)
    assert len(result.times) == len(result.stages)+1 == result.accepted_steps+1
    np.testing.assert_array_equal(model.vector(initial), z)
