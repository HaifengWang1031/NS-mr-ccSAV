"""The scalar transfer can be verified on CPU with opaque device pressures."""
import numpy as np
import pytest

from solver_gpu._stage_summary import StageSummary, checked_stage_records


def test_stage_records_keep_pressure_on_device_and_separate_the_two_constraints():
    pressure = object()
    # The last column is absent in MAC. In FEM the pointwise divergence
    # can be large even when all weak continuity rows pass.
    row = [0.5, 0.4, 0.3, 1.2, 1e-13, 0.2, 1e-16, 1, 1, 1e-14, 1e-15]
    mac, = checked_stage_records(np.array([row]), [pressure], backend='MAC')
    fem, = checked_stage_records(np.array([row + [1e-15]]), [pressure], backend='FEM')
    assert mac.pressure is fem.pressure is pressure
    assert mac.continuity_residual == mac.divergence_inf == fem.divergence_inf == 0.2
    assert fem.continuity_residual == 1e-15
    assert mac.corrections == fem.corrections == [0.4, 0.3]


@pytest.mark.parametrize('solve_ok, message', [(0, 'momentum residual'), (1, 'SAV stage residuals')])
def test_first_failed_stage_names_the_equation_and_stage(solve_ok, message):
    good = StageSummary(predictor=0., first=0., r=0., factor=1., residual=0., divergence=0.,
                        scalar_residual=0., stage_ok=1., solve_ok=1., solve_residual=0.,
                        solve_constraint=0., continuity=0.)
    bad = good._replace(solve_ok=solve_ok, stage_ok=0.)
    with pytest.raises(RuntimeError, match=f'Fourier {message}.*stage 2'):
        checked_stage_records(np.array([good, bad, bad]), [object()]*3,
                              backend='Fourier', equation='momentum')
