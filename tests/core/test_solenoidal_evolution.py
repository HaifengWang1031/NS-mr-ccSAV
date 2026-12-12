"""Nonlinear SDIRK3-mr-ccSAV evolution in the no-slip polynomial curl space."""

from collections.abc import Callable

import numpy as np
import pytest
import sympy as sy

from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.core import State
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Array, Space
from solver.spectral.solenoidal_model import SolenoidalModel


def _problem(linear_solver: str = 'direct') -> tuple[SolenoidalModel, Array, Callable[[State], float]]:
    """An evolving polynomial vortex represented exactly in space, with physical r=0."""
    space = Space(6, 2., 1.)
    nu = .01
    model = SolenoidalModel(space, nu, linear_solver=linear_solver)
    x, y, t = sy.symbols('x y t')
    psi = 4*x**2*(2-x)**2*y**2*(1-y)**2 * sy.exp(-t)*(1+(x-1)*sy.sin(t))
    u, v = sy.diff(psi, y), -sy.diff(psi, x)
    pressure = (x*y-.5)*sy.cos(t)

    def momentum(q, axis):
        return (sy.diff(q, t) - nu*(sy.diff(q, x, 2) + sy.diff(q, y, 2))
                + u*sy.diff(q, x) + v*sy.diff(q, y) + sy.diff(pressure, axis))

    fields = (u, v, momentum(u, x), momentum(v, y))
    ux, uy, fx, fy = [sy.lambdify((x, y, t), q, 'numpy', cse=True) for q in fields]
    initial = model.project_velocity(lambda a, b: ux(a, b, 0.), lambda a, b: uy(a, b, 0.), extra=8)

    def force(time: float) -> Array:
        bx = model.project(lambda a, b: fx(a, b, time), extra=8)
        by = model.project(lambda a, b: fy(a, b, time), extra=8)
        return np.concatenate((bx.ravel(), by.ravel()))

    def velocity_error(state: State) -> float:
        xq, wx, yq, wy = space.nodes(extra=10)
        xx, yy = np.meshgrid(xq, yq)
        du = space.evaluate(state.u, xq, yq) - ux(xx, yy, state.t)
        dv = space.evaluate(state.v, xq, yq) - uy(xx, yy, state.t)
        return float(np.sqrt(np.sum(np.outer(wy, wx)*(du**2 + dv**2))))

    model.force = force
    return model, initial, velocity_error


def test_nonlinear_manufactured_velocity_is_third_order_in_time() -> None:
    model, velocity, error = _problem()
    initial = model.state(0., velocity)
    assert error(initial) < 1e-13
    errors = []
    for count in (8, 16, 32):
        result = integrate(model, SDIRK3MRSAV(gamma=2.), initial, [.2/count]*count)
        assert result.status == 'complete', result.error
        assert abs(result.final.t - .2) < 1e-14
        errors.append(error(result.final))
        for stages in result.stages:
            assert len(stages) == 4
            for stage in stages:
                assert stage['correction_count'] == 2
                assert 0. <= stage['residual'] < 1e-11
                assert 0. <= stage['scalar_residual'] < 1e-11
                assert 0. <= stage['divergence_inf'] < 1e-11
                assert 0. <= stage['continuity_residual'] < 1e-11
    rates = np.log2(np.array(errors[:-1])/errors[1:])
    assert np.all((2.9 < rates) & (rates < 3.1)), (errors, rates)
    assert errors[-1] < 1e-9 and abs(result.final.r) < 1e-11


@pytest.mark.parametrize('linear_solver', ['direct', 'woodbury'])
def test_scalar_rejection_replays_all_accepted_states_with_nonzero_r(linear_solver: str) -> None:
    # Nonzero r changes the coupling. Compare to the same accepted steps from a fresh state.
    model, velocity, _ = _problem(linear_solver)
    scheme = SDIRK3MRSAV(gamma=2.)
    initial = model.state(0., velocity.copy(), r=.12)
    accepted: list[State] = []
    result = integrate_adaptive(model, scheme, initial, .08, .08,
                                controller=PIController(atol=1e-9, rtol=1e-4),
                                scalar_control=ScalarErrorControl(atol=1e-8, gamma=scheme.gamma),
                                on_accept=accepted.append)
    assert result.status == 'complete', result.error
    if linear_solver == 'woodbury':
        # One initial projection and four two-column batches per trial, including retries.
        assert model.stokes.woodbury is not None
        assert model.stokes.woodbury.solves == 2*(1 + 4*result.attempted_steps)
    first = result.attempts[0]
    assert not first['accepted'] and first['reason'] == 'error_exceeded'
    assert float(first['error_u']) < 1. < float(first['error_r'])
    assert result.final.t == .08 and 0. < result.final.r < .12
    steps = [float(a['step']) for a in result.attempts if a['accepted']]
    assert len(steps) == len(accepted) == result.accepted_steps > 1
    replayed: list[State] = []
    replay = integrate(model, scheme, model.state(0., velocity, r=.12), steps, on_accept=replayed.append)
    assert replay.status == 'complete', replay.error
    for a, b in zip(accepted, replayed, strict=True):
        assert a.t == b.t and a.r == b.r
        np.testing.assert_array_equal(model.vector(a), model.vector(b))
        assert model.max_abs(model.apply_D(model.vector(a))) < 1e-11
