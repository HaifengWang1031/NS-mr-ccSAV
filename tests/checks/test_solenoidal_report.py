"""Offline comparison of fixed and genuinely adaptive benchmark records."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pytest

from run_support.source import source_fingerprint
from tools.report_solenoidal import main, report


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _group(pi=False):
    ids = []
    for solver in ('direct', 'woodbury'):
        for i, cost in enumerate([.002, .009, .001]):
            name = f"{'pi' if pi else 'fixed'}-{solver}-{i}"
            ids.append(name)
            path = Path('runs/solenoidal') / name
            path.mkdir(parents=True)
            config = dict(run_id=name, method='strong', linear_solver=solver, projection='woodbury',
                          nu=.01, device='cuda' if pi else 'cpu', size=8, dt=.2 if pi else .1,
                          variable=False, adaptive_until=.2 if pi else None, steps=3, warmup=1, sample=3,
                          atol=1e-9, rtol=1e-7, scalar_atol=.01)
            env = dict(host='node', python='3.14', numpy='2', job=str(i))
            cost *= 2 if solver == 'direct' else 1
            timing: dict[str, Any]
            if pi:
                env.update(gpu='H100', cupy='14', mps='25')
                trial = dict(controller='PIController', boundary_partition=False, output_truncated=False,
                             t=0., step=.1, factor=1., accepted=True, reason='', previous_accepted_error=None,
                             previous_accepted_error_u=None, previous_accepted_error_r=None,
                             error=.4, error_u=.4, error_r=.2, scalar_defect=.002)
                attempts = [dict(trial, step=.2, factor=.5, accepted=False, reason='error_exceeded',
                                 error=2., error_u=2.), trial, dict(trial, t=.1, previous_accepted_error=.4,
                                 previous_accepted_error_u=.4, previous_accepted_error_r=.2)]
                timing = dict(advance_s=cost, attempts=attempts, accepted_steps=2, rejected_steps=1)
            else:
                timing = dict(advance_s=.05+2*cost, step_s=[.05, cost, cost], first_step_s=.05,
                              median_step_ms=1000*cost)
            maxima = dict(residual=2e-14, scalar_residual=1e-17, continuity_residual=1e-15, divergence_inf=3e-15)
            metrics = dict(stokes_factorizations=3 if pi else 1, stokes_solves=12 if solver == 'direct' else 24)
            samples = [dict(step=k, t=.1*k, r=0., velocity_l2_error=(i+1)*1e-10, divergence_inf=0.)
                       for k in ([2] if pi else [1, 3])]
            record = dict(config=config, environment=env, source_sha256='a'*64, stage_max=maxima, samples=samples,
                          solver_metrics=metrics, setup_s=.001, total_s=.001+timing['advance_s'], **timing)
            (path/'record.json').write_text(json.dumps(record))
    return ids


def test_report_uses_warmed_steps_and_whole_pi_time_without_writing_runs():
    fixed, pi = _group(), _group(pi=True)
    before = {p: p.read_bytes() for p in Path('runs').glob('solenoidal/*/record.json')}
    main(['--report-id', 'compare', '--run-id', *pi, '--run-id', *fixed])
    root = Path('reports/solenoidal/compare')
    analysis = json.loads((root/'analysis.json').read_text())
    assert analysis['status'] == 'complete'
    assert analysis['parameters']['run_ids'] == pi+fixed
    assert analysis['source']['source_files']['tools/report_solenoidal.py'] == sha256(
        Path(report.__code__.co_filename).read_bytes()).hexdigest()
    assert {r['path']: r['sha256'] for r in analysis['inputs']} == {
        p.as_posix(): sha256(data).hexdigest() for p, data in before.items()}
    page = (root/'index.html').read_text()
    assert '共享 MPS 25%' in page and 'H100' in page and all(name in page for name in fixed+pi)
    with (root/'summary.csv').open() as stream:
        direct, woodbury, direct_pi, woodbury_pi = csv.DictReader(stream)
    assert float(direct['median_step_ms']) == 4 and float(woodbury['speedup']) == 2
    assert float(direct['total_s']) == pytest.approx(.059)
    assert float(direct_pi['total_s']) == .005 and float(woodbury_pi['speedup']) == pytest.approx(5/3)
    assert woodbury_pi['rejected_steps'] == '1' and woodbury_pi['median_step_ms'] == ''
    assert float(woodbury_pi['velocity_l2_error']) == 3e-10 and float(direct['divergence_inf']) == 3e-15
    assert len(direct['analysis_sha256']) == 64 and len(direct['record_sha256'].split()) == 3
    with pytest.raises(FileExistsError):
        report(pi, 'compare')
    assert (root/'index.html').read_text() == page and before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize('package', ['solver_gpu', 'solver/cuda'])
def test_cuda_provenance_compares_driver_runtime_and_libraries_across_jobs(package):
    ids = _group(pi=True)
    for index, name in enumerate(ids):
        path = Path('runs/solenoidal') / name / 'record.json'
        r = json.loads(path.read_bytes())
        # These flags have no effect when the PI controller owns the step count.
        r['config'].update(steps=10+index, warmup=index, sample=index+1)
        cuda = dict(gpu='H100', cupy='14', mps='25', driver=13000, runtime=12090,
                    packages={'nvidia-cusolver-cu12': '11.7.5.82'})
        files = ('uv.lock', 'pyproject.toml', '.python-version', 'tools/benchmark_solenoidal.py',
                 'run_support/source.py', 'solver/__init__.py', f'{package}/__init__.py')
        r['source_sha256'] = source_fingerprint(dict.fromkeys(files, 'b'*64))
        r['provenance'] = dict(source_schema=2, code_sha256=r['source_sha256'], job_id=str(index),
                               source_files=dict.fromkeys(files, 'b'*64), cuda=cuda)
        for a in r['attempts']:
            a.update(stokes_solves=4 if 'direct' in name else 8, stokes_factorizations=1)
        path.write_text(json.dumps(r))
    assert report(ids, 'separate-jobs').is_dir()
    for key, value in [('driver', 12090), ('runtime', 12080), ('packages', {'nvidia-cusolver-cu12': 'changed'})]:
        r['provenance']['cuda'] = dict(cuda, **{key: value})
        path.write_text(json.dumps(r))
        with pytest.raises(ValueError, match='环境或源码不同'):
            report(ids, key)
    r['provenance']['cuda'] = cuda
    r['provenance']['source_files']['uv.lock'] = 'c'*64
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError, match='计算来源无效'):
        report(ids, 'stale-digest')


@pytest.mark.parametrize('failure', ['stage', 'diagnostic', 'velocity-estimate'])
def test_legacy_pi_retries_use_completed_work_and_preserve_history(failure):
    ids = _group(pi=True)
    for name in ids:
        path = Path('runs/solenoidal') / name / 'record.json'
        r = json.loads(path.read_bytes())
        trial = r['attempts'][0]
        if failure == 'stage':
            trial.update(reason='LinAlgError: singular shift', error=None, error_u=None,
                         error_r=None, scalar_defect=None)
            r['solver_metrics']['stokes_solves'] -= 2
        elif failure == 'diagnostic':
            trial.update(reason='FloatingPointError: Nonfinite diagnostic', error=.4, error_u=.4)
        else:
            trial.update(reason='nonfinite_error', error=None, error_u=None)
        path.write_text(json.dumps(r))
    assert report(ids, 'retried').is_dir()
    r['attempts'][1]['previous_accepted_error_u'] = .4
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError, match='历史'):
        report(ids, 'bad-history')


@pytest.mark.parametrize('bad', ['source', 'projection', 'nu', 'mps', 'endpoint', 'attempt', 'decision',
                                 'median', 'residual', 'missing', 'duplicate', 'path', 'accepted-null',
                                 'false-nonfinite', 'false-exception', 'unknown-reason', 'solves',
                                 'last-factor', 'invalid-metadata'])
def test_incomplete_or_incomparable_runs_leave_no_report(bad):
    ids = _group(pi=bad != 'median')
    path = Path('runs/solenoidal') / ids[-1] / 'record.json'
    r = json.loads(path.read_bytes())
    match bad:
        case 'source': r['source_sha256'] = 'b'*64
        case 'projection': r['config']['projection'] = 'direct'
        case 'nu': r['config']['nu'] = .02
        case 'mps': r['environment']['mps'] = '50'
        case 'endpoint': r['samples'][-1]['t'] = .19
        case 'attempt': r['attempts'][0]['factor'] = .4
        case 'last-factor': r['attempts'][-1]['factor'] = 99
        case 'invalid-metadata': r['solver_metrics']['extra'] = float('nan')
        case 'accepted-null': r['attempts'][1].update(error_u=None, error=None)
        case 'false-nonfinite': r['attempts'][0].update(reason='nonfinite_error', error=None)
        case 'false-exception': r['attempts'][0].update(reason='RuntimeError: false exception')
        case 'unknown-reason': r['attempts'][0].update(reason='unknown')
        case 'solves': r['solver_metrics']['stokes_solves'] -= 1
        case 'decision':
            r['attempts'] = [dict(r['attempts'][1], step=.2)]
            r.update(accepted_steps=1, rejected_steps=0)
            r['samples'][0]['step'] = 1
            r['solver_metrics'].update(stokes_factorizations=1, stokes_solves=8)
        case 'median': r['median_step_ms'] *= 2
        case 'residual': r['stage_max']['residual'] = float('nan')
        case 'missing': ids.pop()
        case 'duplicate': ids[-1] = ids[0]
        case 'path': ids[-1] = '../unsafe'
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        report(ids, 'compare')
    assert not Path('reports').exists()
