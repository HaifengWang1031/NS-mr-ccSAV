"""End-to-end equivalence of the two storage layouts for wall tearing."""
import numpy as np

from solver.fourier_legendre import TearingModel, TearingParameters
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


def test_compact_tearing_matches_dense_trajectory_and_off_grid_fields() -> None:
    space = TearingParameters().space(4, 128)
    dense = TearingModel(space)
    compact = TearingModel(space, compact=True)
    q0 = dense.vector(dense.initial())
    initial = compact.vector(compact.initial())
    np.testing.assert_allclose(initial, q0, atol=2.e-12, rtol=0.)

    # The physical initial layer alone leaves velocity and most phases at zero.
    perturbation = 1.e-4*np.random.default_rng(712).normal(size=dense.size)
    reference = dense.state(0., q0+perturbation)
    state = compact.state(0., initial+perturbation)
    scheme = SDIRK3MRSAV(gamma=1000.)
    for dt in (1.e-4, .0016, .00625):
        expected = scheme.step(dense, reference, dt)
        actual = scheme.step(compact, state, dt)
        reference, state = expected.state, actual.state
        np.testing.assert_allclose(compact.vector(state), dense.vector(reference), atol=2.e-12, rtol=0.)
        assert actual.embedded_velocity is not None and expected.embedded_velocity is not None
        np.testing.assert_allclose(actual.embedded_velocity, expected.embedded_velocity, atol=2.e-12, rtol=0.)
        assert abs(state.r-reference.r) < 2.e-12
        assert len(actual.stages) == 4
        for stage in actual.stages:
            assert all(0. <= error < 1.e-10 for error in (
                stage.residual, stage.scalar_residual, stage.continuity_residual, stage.divergence_inf))

    x, y = np.array([.07, 2.51, 7.3]), np.linspace(-4., 4., 23)
    np.testing.assert_allclose(compact.flux(state, x, y), dense.flux(reference, x, y), atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(compact.physical_fields(state, x, y),
                               dense.physical_fields(reference, x, y), atol=2.e-10, rtol=0.)
    measured, baseline = compact.diagnostics(state), dense.diagnostics(reference)
    for key in ('mean_flow_rate', 'centerline_velocity', 'core_normal_rms', 'total_dissipation_integral'):
        np.testing.assert_allclose(measured[key], baseline[key], atol=2.e-12, rtol=0., err_msg=key)
