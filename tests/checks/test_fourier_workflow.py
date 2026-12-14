"""Exercise record I/O. The simulated legacy label is no numerical reference."""
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from run_support.source import digest
from tools import benchmark_fourier, report_fourier


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['benchmark_fourier', '--run-id', 'new', '--case', 'forced',
                                     '--n', '16', '--steps', '2', '--repeat', '1'])
    benchmark_fourier.main()
    root = tmp_path/'runs/fourier_single'
    old = shutil.copytree(root/'new', root/'old')
    meta = json.loads((old/'manifest.json').read_text())
    assert meta['status'] == 'complete' and meta['space']['discretization'] == 'fourier_solenoidal'
    assert meta['space']['coefficient_layout'] == 'transverse_complex_v1'
    del meta['space']['coefficient_layout']
    meta['space']['discretization'] = 'fourier_leray'
    meta['config']['run_id'] = 'old'
    (old/'manifest.json').write_text(json.dumps(meta))
    return root


def test_cpu_benchmark_and_read_only_report(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = {p: digest(p) for p in runs.glob('*/*')}
    monkeypatch.setattr(sys, 'argv', ['report_fourier', '--pair', 'old', 'new', '--report-id', 'sample'])
    report_fourier.main()
    out = Path('reports/fourier_single/sample')
    with (out/'comparison.csv').open() as f:
        row, = csv.DictReader(f)
    assert (row['old_run'], row['new_run'], row['steps']) == ('old', 'new', '2')
    assert float(row['magnetic_diff']) == 0. and float(row['speedup']) == 1.
    assert 'comparison.csv' in (out/'summary.md').read_text()
    with pytest.raises(SystemExit):
        report_fourier.main()  # Refuse to overwrite an existing report.
    assert before == {p: digest(p) for p in runs.glob('*/*')}


def test_mismatched_or_damaged_pair_cannot_claim_speedup(runs: Path) -> None:
    with pytest.raises(ValueError, match='布局'):
        report_fourier.compare('new', 'old')
    manifest = runs/'new/manifest.json'
    original = manifest.read_text()
    meta = json.loads(original)
    manifest.write_text(json.dumps(dict(meta, physics=dict(meta['physics'], drag=.5))))
    with pytest.raises(ValueError, match='配置'):
        report_fourier.compare('old', 'new')
    manifest.write_text(original)

    result = runs/'new/result.npz'
    with np.load(result, allow_pickle=False) as record:
        data = dict(record)
    data['stage_residual'][0, 1] = 1.e-4
    np.savez(result, **data)
    with pytest.raises(ValueError, match='SHA256'):
        report_fourier.compare('old', 'new')
    meta['sha256'] = digest(result)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='stage_residual'):
        report_fourier.compare('old', 'new')
    assert not Path('reports').exists()
