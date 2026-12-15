"""The fused device transfer must match the original stack, including failure flags."""
import numpy as np
import pytest

from solver.cuda.stage_summary import StageSummary


def test_pack_stage_preserves_order_flags_and_nonfinite_values():
    cp = pytest.importorskip('cupy')
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100):
            pytest.skip(f'CUDA device unavailable: {exc}')
        raise
    if not count:
        pytest.skip('No visible CUDA device')

    values = cp.asarray([-.2, .3, .4, 1.2, 1e-15, .12, -0., 0., 1., np.inf, np.nan, 1e-12])
    for n in (11, 12):
        fields = list(values[:n])
        fields[7:9] = list(values[7:9].astype(cp.bool_))
        row = StageSummary(*fields).pack()
        assert row.dtype == cp.float64
        np.testing.assert_array_equal(row.get(), cp.stack(fields).get())
