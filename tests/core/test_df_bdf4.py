"""Independent quadrature, time order and history checks for Qin et al. (2026)."""
from contextlib import closing

import numpy as np
from numpy.polynomial.legendre import legder, legvander
import pytest

from solver.schemes.df_bdf4 import BDFHistory, DFBDF4
from solver.spectral.mhd import LegendreMHD, Space
from solver.spectral.mhd_picard import FrozenFields, relative_updates
from tests.core.test_legendre_mhd import ETA, NU, SPACE, Exact, exact  # noqa: F401


def test_mixed_rhs_and_update_norms() -> None:
    """Direct differentiated transport at a different quadrature, nonparallel fields."""
    n = 13
    space = Space(n, 1.7, 1.2)
    rng = np.random.default_rng(102)
    with closing(LegendreMHD(space, NU, ETA, background_bx=.2, background_by=-.17)) as m:
        def random_state() -> np.ndarray:
            uv = m.stokes.Z @ rng.normal(size=m.stokes.Z.shape[1])
            return np.r_[.03*uv, .001*rng.normal(size=n*n)]

        advector, z = random_state(), random_state()
        frozen = FrozenFields.evaluate(m, advector)
        rhs = frozen.load(m, z)
        x, wx, y, wy = space.nodes(extra=22)
        w = np.outer(wx, wy)
        basis = np.eye(n+2, n) - np.eye(n+2, n, k=-2)

        def axis(points: np.ndarray, length: float, order: int) -> np.ndarray:
            b = legder(basis, order, scl=2/length, axis=0)
            return legvander(2*points/length-1, len(b)-1) @ b

        X, D, H = [axis(x, space.lx, i) for i in range(3)]
        Y, E, K = [axis(y, space.ly, i) for i in range(3)]

        def value(packed: np.ndarray) -> np.ndarray:
            u, v, a = packed.reshape(3, n, n)
            return np.stack((X@u@Y.T, X@v@Y.T, X@a@E.T+.2, -D@a@Y.T-.17))

        U, V, Bx, By = value(advector)
        u, v, _, _ = value(z)
        cu, cv, a = z.reshape(3, n, n)
        j = -H@a@Y.T - X@a@K.T

        def transport(c: np.ndarray) -> np.ndarray:
            return U*(D@c@Y.T) + V*(X@c@E.T)

        emf = w*(u*By-v*Bx)
        expected = np.stack((X.T@(w*(-transport(cu)-j*By))@Y,
                             X.T@(w*(-transport(cv)+j*Bx))@Y,
                             -H.T@emf@Y-X.T@emf@K)).ravel()
        np.testing.assert_allclose(rhs, expected, atol=1.e-12, rtol=1.e-12)
        assert abs(z @ rhs) < 1.e-12
        lhs = value(z)
        delta2 = np.sum(w*(lhs-value(advector))**2, axis=(1, 2)).reshape(2, 2).sum(1)
        mass2 = np.sum(w*lhs**2, axis=(1, 2)).reshape(2, 2).sum(1)
        np.testing.assert_allclose(relative_updates(m, z, advector), delta2/mass2, rtol=1.e-12)


def test_order_and_start(exact: Exact) -> None:
    """Time-dependent primitive forcing including a pressure gradient."""
    with closing(LegendreMHD(SPACE, NU, ETA)) as m:
        m.force = lambda t: m.load(*exact(m.x, m.y, t)[4:])
        initial = m.state(0., m.project(*exact(m.x, m.y, 0.)[:4]))
        target = np.asarray(exact(m.x, m.y, .2)[:4])
        errors = []
        for steps in (16, 32, 64):
            h = BDFHistory.start(m, initial, .2/steps)
            for _ in range(3, steps):
                result = DFBDF4(epsilon=1.e-24).step(m, h)
                assert max(result.max_divergence, result.max_linear_residual) < 1.e-10
                h = result.history
            assert h.t == pytest.approx(.2)
            err = np.asarray(m.sample(h.values[0])[:4])-target
            squared = np.sum(m.weight*err**2, axis=(1, 2))
            errors.append(np.sqrt(squared.reshape(2, 2).sum(1)))
        rates = np.log2(np.array(errors[:-1])/np.array(errors[1:]))
        assert np.all((3.6 < rates[-1]) & (rates[-1] < 4.4)), (errors, rates)


def test_restart_and_failed_iteration_leave_input_unchanged() -> None:
    with closing(LegendreMHD(SPACE, NU, ETA, background_bx=.2, linear_solver='woodbury')) as m:
        z = np.zeros(3*m.modes)
        z[2*m.modes] = .012
        h = BDFHistory.start(m, m.state(0., z), .003)
        original = np.array(h.values)
        with pytest.raises(RuntimeError, match='Picard failed'):
            DFBDF4(epsilon=1.e-32, max_iterations=1).step(m, h)
        np.testing.assert_array_equal(h.values, original)
        nodes = [m.state(i*h.dt, q.copy()) for i, q in enumerate(reversed(h.values))]
        with pytest.raises(ValueError):
            BDFHistory.from_states(m, nodes, h.dt*2)
        replay = BDFHistory.from_states(m, nodes, h.dt)
        method = DFBDF4()
        r, s = method.step(m, h), method.step(m, replay)
        np.testing.assert_array_equal(r.history.values, s.history.values)
        np.testing.assert_array_equal(r.history.values[1:], original[:3])
        assert max(r.velocity_ratio_sq, r.magnetic_ratio_sq) < method.epsilon


def test_zero_solution_and_zero_denominator() -> None:
    with closing(LegendreMHD(SPACE, NU, ETA)) as m:
        z = np.zeros(3*m.modes)
        h = BDFHistory.start(m, m.state(0., z), .01)
        result = DFBDF4().step(m, h)
        assert result.iterations == 1
        assert result.velocity_ratio_sq == result.magnetic_ratio_sq == 0.
        assert relative_updates(m, z, z+1.) == (np.inf, np.inf)
