"""The scalar transfer can be verified on CPU with opaque device pressures."""
import numpy as np
import pytest

from solver.column_checks import ColumnChecks
from solver.cuda.stage_summary import StageSummary, checked_stage_records
from solver.spectral.cuda._layout import MHDPair, StageFields, StokesBatch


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


def test_flat_responses_keep_the_two_verdicts_and_their_distinct_pressure_fields():
    velocity = np.arange(36.).reshape(2, 18)
    pressure = np.arange(50.).reshape(2, 25) + 100
    checks = ColumnChecks(np.array([.2, .1]), np.array([.01, .03]), np.array([True, False]))
    rows = checks.rows(np)
    batch = StokesBatch(velocity, pressure, rows)
    restored = StokesBatch.unpack(batch.pack(np), velocity, 25)
    for old, new in zip(batch, restored, strict=True):
        np.testing.assert_array_equal(old, new)

    fields = np.arange(54.).reshape(2, 27)
    pair = MHDPair(fields, rows, np.array([.05, .07]))
    packed = pair.pack(np)
    assert packed.size == MHDPair.size(27)
    recovered = MHDPair.unpack(packed, 27)
    np.testing.assert_array_equal(recovered.fields, fields)
    np.testing.assert_array_equal(recovered.magnetic, [.05, .07])
    per_rhs = ColumnChecks.from_rows(recovered.stokes)
    np.testing.assert_array_equal(per_rhs.valid, [True, False])
    assert per_rhs.worst() == ColumnChecks(.2, .03, False)


@pytest.mark.parametrize('size', [18, 27])
def test_stage_buffer_separates_fields_from_pressure_and_current_time_coefficients(size):
    fields = np.arange(3*size, dtype=float).reshape(3, size)
    pressure = np.arange(25.) + 100
    stage = StageFields(*fields, pressure, .004, .02, np.array(-.003))
    packed = stage.pack(np)
    assert packed.size == StageFields.size(size, pressure.size)
    for original, restored in zip(stage, StageFields.unpack(packed, size), strict=True):
        np.testing.assert_array_equal(original, restored)
