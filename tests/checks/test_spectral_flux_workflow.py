"""Tiny CPU runs exercise all six export layouts and the independent numerical gate."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from run_support.source import digest
from tools import benchmark_spectral_flux, report_spectral_flux


def test_matched_flux_runs_and_damaged_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--run-id', 'a', '--fourier-sizes', '16',
                                     '--legendre-sizes', '8', '--calls', '1', '--steps', '1', '--repeat', '1'])
    benchmark_spectral_flux.main()
    root = Path('runs/spectral_flux')
    b = shutil.copytree(root/'a', root/'b')
    meta = json.loads((b/'manifest.json').read_text())
    meta['config']['run_id'] = 'b'
    (b/'manifest.json').write_text(json.dumps(meta))
    before = {p: digest(p) for p in root.glob('*/*')}
    monkeypatch.setattr(sys, 'argv', ['report', '--before', 'a', '--after', 'b', '--report-id', 'test'])
    report_spectral_flux.main()
    assert before == {p: digest(p) for p in root.glob('*/*')}
    report = json.loads(Path('reports/spectral_flux/test/comparison.json').read_text())
    assert len(report['cases']) == 6
    assert all(row['step_ms']['speedup'] == 1. for row in report['cases'].values())
    tag = 'legendre-mhd-lid-8'
    path = b/f'{tag}.npz'
    with np.load(path, allow_pickle=False) as record:
        data = dict(record)
    assert abs(data['lifting_work']) > 1.e-5
    data['stage_residual'][0, 2] = 1.e-4
    np.savez(path, **data)
    with pytest.raises(ValueError, match='SHA256'):
        report_spectral_flux.compare('a', 'b')
    meta['results'][tag]['sha256'] = digest(path)
    (b/'manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='stage_residual'):
        report_spectral_flux.compare('a', 'b')
