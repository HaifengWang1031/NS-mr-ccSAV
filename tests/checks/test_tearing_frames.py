"""Check portable snapshot coefficients independently of the solver basis."""
import numpy as np
from numpy.polynomial.legendre import legvander, legder
import pytest

from solver.fourier_legendre import TearingModel, TearingParameters
from tools.tearing import requests
from tools.tearing_frames import canonical, tail_energy


def test_requested_time_union() -> None:
    t = requests(400.)
    assert len(t) == 936 and set(range(401)).issubset(t)
    assert np.min(np.diff(t)) == pytest.approx(.1)
    assert requests(10.) == list(range(11))


@pytest.mark.parametrize('n', [17, 128])
def test_exported_potentials_reconstruct_both_fields_and_spectral_tail(n: int) -> None:
    m = TearingModel(TearingParameters().space(8, n))
    q = np.random.default_rng(127).normal(size=m.space.shape)
    psi, a = canonical(m, q.ravel())
    x = np.linspace(.01, 2.5, 33)
    z = np.linspace(-1., 1., 44)
    X = m.space.fourier(x)
    dz = legvander(z, n+2)
    Z = legvander(z, n+3)
    stream = psi.copy()
    stream[0] = 0.
    u = legder(stream, axis=1)
    u[0] = psi[0, :-1]
    v = -m.space.signed[:, None]*stream[m.space.partner]
    bx = -legder(a, axis=1)
    by = m.space.signed[:, None]*a[m.space.partner]
    samples = X@u@dz.T, X@v@Z.T, X@bx@dz.T, X@by@Z.T
    ref = m.evaluate(m.state(0., q.ravel()), x, z)
    np.testing.assert_allclose(samples, ref[:4], atol=1.e-10)
    freq, high = tail_energy(q, psi, a, m.space.kappa)
    weights = 2/(2*np.arange(n+4)+1)
    cut = 7*n//8+1
    direct = sum(float((f[:, cut:]**2*weights[cut:f.shape[1]]).sum()) for f in (u, v, bx, by))
    assert high == pytest.approx(direct/(q*q).sum(), rel=1.e-10)
    assert freq == pytest.approx((q[:, [8,16], :]**2).sum()/(q*q).sum())
