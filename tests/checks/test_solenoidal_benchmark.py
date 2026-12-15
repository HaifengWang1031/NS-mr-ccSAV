"""The benchmark leaves explicit, independent records for both Legendre spaces."""
import csv
import json
import sys

import pytest

from solver.adaptivity import ScalarErrorControl
from solver.spectral.solenoidal_model import SolenoidalModel
from tools import benchmark_solenoidal
from tools.report_solenoidal import report


def test_two_methods_run_the_same_forced_vortex(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    records = {}
    for method in ('weak', 'strong'):
        monkeypatch.setattr(sys, 'argv', ['benchmark_solenoidal', '--method', method, '--run-id', method,
                                         '--size', '12', '--steps', '6', '--sample', '2', '--variable'])
        benchmark_solenoidal.main()
        path = tmp_path/'runs'/'solenoidal'/method/'record.json'
        record = records[method] = json.loads(path.read_text())
        assert record['config']['method'] == method
        source = record['provenance']
        assert source['code_sha256'] == record['source_sha256']
        assert {'uv.lock', 'pyproject.toml', 'tools/benchmark_solenoidal.py'} <= source['source_files'].keys()
        assert not any(path.startswith('solver_gpu/') or '/cuda/' in path for path in source['source_files'])
        assert [s['step'] for s in record['samples']] == [1, 2, 4, 6]
        assert abs(record['samples'][-1]['t']-.06) < 1e-14
        assert record['samples'][-1]['velocity_l2_error'] < 1e-6
        assert len(record['step_s']) == 6 and min(record['step_s']) > 0
        assert record['stage_max']['residual'] < 1e-10
    assert records['strong']['source_sha256'] == records['weak']['source_sha256']
    assert records['strong']['stage_max']['divergence_inf'] < 1e-12
    assert records['weak']['stage_max']['divergence_inf'] > 1e-8


def test_adaptive_benchmark_counts_retries_and_refinement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    decisions = []
    for solver in ('direct', 'woodbury'):
        monkeypatch.setattr(sys, 'argv', ['benchmark_solenoidal', '--method', 'strong',
                                         '--size', '16', '--linear-solver', solver, '--run-id', solver,
                                         '--projection', 'woodbury', '--dt', '.2', '--adaptive-until', '.2'])
        benchmark_solenoidal.main()
        record = json.loads((tmp_path/'runs'/'solenoidal'/solver/'record.json').read_text())
        trials = record['attempts']
        decisions.append([trial['accepted'] for trial in trials])
        assert record['rejected_steps'] > 0
        assert record['accepted_steps'] + record['rejected_steps'] == len(trials)
        assert record['total_s'] == record['setup_s'] + record['advance_s']
        assert record['samples'][-1]['t'] == .2
        assert record['samples'][-1]['velocity_l2_error'] < 1e-7
        assert record['solver_metrics']['stokes_solves'] == (8 if solver == 'woodbury' else 4)*len(trials)
    assert decisions[0] == decisions[1]


def test_recovered_stage_and_nonfinite_retries_survive_offline_comparison(tmp_path, monkeypatch):
    """Inject a failure after one stage solve, then a failed estimate after four solves."""
    monkeypatch.chdir(tmp_path)
    solve = SolenoidalModel.solve_columns
    defect = ScalarErrorControl.defect
    for solver in ('direct', 'woodbury'):
        failures = ['estimate', 'stage']

        def interrupted_stage(self, *args, **kwargs):
            solved = solve(self, *args, **kwargs)
            if failures and failures[-1] == 'stage':
                failures.pop()
                raise RuntimeError('interrupted after one solve')
            return solved

        def nonfinite_estimate(self, *args, **kwargs):
            if failures and failures[-1] == 'estimate':
                failures.pop()
                return float('inf')
            return defect(self, *args, **kwargs)

        monkeypatch.setattr(SolenoidalModel, 'solve_columns', interrupted_stage)
        monkeypatch.setattr(ScalarErrorControl, 'defect', nonfinite_estimate)
        # Keep the growth limiter active after the forced failures so the
        # comparison does not depend on roundoff in tiny embedded errors.
        monkeypatch.setattr(sys, 'argv', ['benchmark_solenoidal', '--method', 'strong', '--size', '8',
                                         '--linear-solver', solver, '--run-id', solver, '--dt', '.01',
                                         '--adaptive-until', '.01', '--atol', '.01', '--scalar-atol', '.01'])
        benchmark_solenoidal.main()

    ids = ['direct', 'woodbury']
    directory = report(ids, 'retries')
    with (directory/'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row, batches in zip(rows, (1, 2), strict=True):
        name = row['linear_solver']
        path = tmp_path/'runs'/'solenoidal'/name/'record.json'
        record = json.loads(path.read_text())
        first, second, *tail = record['attempts']
        assert first['error_u'] is first['error_r'] is None
        assert first['stokes_solves'] == batches
        assert second['error_u'] is not None and second['error_r'] is None
        assert second['stokes_solves'] == 4*batches
        assert record['solver_metrics']['stokes_solves'] == (5 + 4*len(tail))*batches
        assert record['solver_metrics']['stokes_factorizations'] == sum(
            a['stokes_factorizations'] for a in record['attempts'])
        assert 'RuntimeError' in row['rejection_reasons'] and 'nonfinite_error' in row['rejection_reasons']

    page = (directory/'index.html').read_text()
    assert 'RuntimeError' in page and 'nonfinite_error' in page
    first['stokes_solves'] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='求解次数'):
        report(ids, 'wrong-count')
