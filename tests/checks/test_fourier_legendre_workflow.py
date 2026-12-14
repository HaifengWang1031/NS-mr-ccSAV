"""The channel commands publish inspectable, independent run and report records."""
import json
import sys

import numpy as np
import pytest

from run_support.source import digest
from tools import channel_branch, fourier_legendre, report_channel_branch


def test_adaptive_history_has_accepted_nodes_and_rejected_trials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['fourier_legendre', '--run-id', 'small', '--sizes', '4x8',
                                      '--case', 'adaptive', '--steps', '6', '--repeat', '1'])
    fourier_legendre.main()
    out = fourier_legendre.ROOT/'small'
    info = json.loads((out/'manifest.json').read_text())
    assert info['status'] == 'complete'
    rows = {r['policy']: r for r in info['results']}
    assert set(rows) == {'fixed', 'alternating', 'pi', 'reference'}
    for row in rows.values():
        assert row['end'] == pytest.approx(.012)
        assert digest(out/row['file']) == info['files'][row['file']]
    row = rows['pi']
    with np.load(out/row['file'], allow_pickle=False) as data:
        accepted = data['attempt_accepted']
        assert len(accepted) == row['attempts']
        assert (~accepted).sum() == row['rejected'] > 0
        np.testing.assert_allclose(np.diff(data['time']), data['attempt_step'][accepted])
    with pytest.raises(FileExistsError):
        fourier_legendre.main()


def test_branch_report_checks_q_transfer_and_window_integrity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Keep this test independent of the machine's TeX installation.
    monkeypatch.setattr(report_channel_branch, '_figure', lambda path, data: None)
    for name, points in [('up', (.3, .5)), ('down', (.5, .3))]:
        cfg = channel_branch.Sweep(4, 8, .005, points, 'screen', window=.01, min_windows=2, max_windows=2)
        channel_branch.compute(name, cfg)
    out = report_channel_branch.report('up', 'down', 'compare')
    data = json.loads((out/'analysis.json').read_text())
    assert [r['Q'] for r in data['common']] == [.3, .5]
    folder = channel_branch.ROOT/'up'
    first = folder/'point-00-window-01.npz'
    second = folder/'point-01-window-00.npz'
    with np.load(first) as a, np.load(second) as b:
        u, magnetic = np.split(a['final'], 2)
        assert np.linalg.norm(magnetic) > 0.
        np.testing.assert_allclose(b['initial'], np.r_[u, magnetic*np.sqrt(.3/.5)], atol=0.)
    second.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        report_channel_branch.report('up', 'down', 'damaged')
    assert not (out.parent/'damaged').exists()
