"""Keep integrity validation separate from convergence of an identified event."""
import json
from pathlib import Path

import numpy as np
import pytest

from postprocess.tearing_events import compare, events
from postprocess.tearing_history import read_run
from tools.report_tearing import refinement_axis, report

from .test_tearing_run import _run


def test_portable_prefix_and_full_report_validate_archive_and_physical_units(tmp_path: Path) -> None:
    folder = tmp_path/'staged'
    args = ('--archive', 'full', '--production')
    _run(folder, *args, '--pause-at', '.3')
    with pytest.raises(ValueError, match='natural stop'):
        read_run(folder)
    prefix, _ = read_run(folder, until=.3)
    assert .3 <= prefix['time'] <= .35
    _run(folder, *args, '--resume')
    output = tmp_path/'analysis'
    record = report(folder, output, gate='screen')
    assert record['cap'] == .05 and record['stored'] == record['frames'] == 3
    assert not record['passed'] and 'incomplete event window' in record['failures']
    data = np.genfromtxt(output/'history.csv', delimiter=',', names=True)
    assert data['time'][-1] == 1.2
    assert data['primary_depth'][0] == pytest.approx(.002, rel=1.e-5)
    assert np.all(np.isnan(data['secondary_depth']))
    manifest = json.loads((folder/'manifest.json').read_text())
    path = folder/manifest['blocks'][0]['file']
    with path.open('ab') as stream:
        stream.write(b'damaged')
    with pytest.raises(ValueError, match='checksum'):
        read_run(folder)


def test_different_sheet_or_later_island_cannot_pass_refinement() -> None:
    # The strongest current switches to the opposite X while the same island
    # persists. A much deeper late loop after a gap must not replace its peak.
    t = np.arange(199., 207.)
    a = np.array([1., 2., 1., np.nan, 1., 8., 7., 4.])
    q = np.ones(len(t))
    h = {'time': t, 'requested': t, 'secondary_depth': a, 'secondary_width': a,
         'secondary_o': q, 'secondary_x': q, 'secondary_near_candidates': q,
         'kinetic_energy_integral': np.nan_to_num(a), 'ohmic_dissipation_integral': q,
         'peak_current': q, 'sheet_width_16x': .02*q, 'sheet_width_8x': .02*q,
         'current_saddle_x': q, 'current_peak_x': q, 'current_peak_y': q*0,
         'signed_current': q, 'saddle_spacing': q*np.nan}
    first = events(h, 10.)
    assert first['secondary_depth']['value'] == 2 and first['secondary_tracks'] == 2
    assert compare(first, first, h, h, 10.)['passed']
    shifted = {**h, 'current_saddle_x': np.where(t < 202., 1., 4.)}
    other = events(shifted, 10.)
    assert other['sheet_tracks'] == 2
    result = compare(first, other, h, shifted, 10.)
    assert not result['passed'] and not result['checks']['sheet_202']['passed']
    assert result['checks']['secondary_depth']['passed']
    outside = {**h, 'current_peak_y': q*.1}
    assert not compare(first, events(outside, 10.), h, outside, 10.)['passed']


def test_refinement_needs_a_finer_space_or_tighter_controller() -> None:
    base = {'id': 'a', 'modes': [128, 512], 'rtol': 5.e-5, 'cap': .0125}
    other = {**base, 'id': 'b'}
    with pytest.raises(ValueError, match='itself'):
        refinement_axis(base, base)
    with pytest.raises(ValueError, match='tighter'):
        refinement_axis(base, other)
    with pytest.raises(ValueError, match='single spatial axis'):
        refinement_axis(base, {**other, 'modes': [192, 768]})
    assert refinement_axis(base, {**other, 'modes': [128, 768]}) == 'wall'
    assert refinement_axis(base, {**other, 'rtol': 1.e-5}) == 'time'
