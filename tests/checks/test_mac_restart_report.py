"""Test restart analytics against real HDF5 files with a prescribed PI history."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from run_support.mac_checkpoint import save_checkpoint
from solver.adaptivity import AdaptiveContinuation, AdaptiveResult
from solver.core import State
from solver.mac.grid import MACGrid
from tools import mac_restart_report


def _seal(block, row):
    raw = json.dumps(row).encode()
    checksum = sha256(raw).hexdigest()
    (block / 'record.json').write_bytes(raw)
    (block / 'record.sha256').write_text(checksum + '\n')
    return checksum


def _fixture(name, stops, *, delta=0., reason='error_exceeded', reject=True):
    model = SimpleNamespace(grid=MACGrid(4, 4), nu=.1)
    config = dict(n=4, nu=.1, gamma=1., controller=dict(max_step=.008), initial_step=.008 if reject else .004,
                  scalar_control=dict(atol=.001, gamma=1.), end_time=20., source_sha256='a'*64, device='cpu')
    directory = Path('runs/mac_restart') / name
    (directory / '.tmp-incomplete').mkdir(parents=True)
    parent = None
    start = 0
    for stop in stops:
        block = directory / f'block-{stop:08d}'
        nodes, attempts = [], []
        for k in range(start, stop):
            trial = dict(t=.004*k, step=.004, error=.3, accepted=True, error_u=.3, error_r=.1,
                         scalar_defect=.0001, reason='', factor=1., boundary_partition=False,
                         output_truncated=False, controller='PIController', previous_accepted_error=.3 if k else None,
                         previous_accepted_error_u=.3 if k else None, previous_accepted_error_r=.1 if k else None)
            if not k and reject:
                attempts.append(dict(trial, step=.008, factor=.5, accepted=False, reason=reason, error=2., error_u=2.))
            attempts.append(trial)
            nodes.append(dict(index=k+1, t=.004*(k+1), r=.0001*(k+1), kinetic=1./(k+1), divergence_inf=0.,
                              max_residual=1e-12, max_scalar_residual=1e-14, max_divergence=2e-13,
                              next_step=.004, pool_used_bytes=None, pool_reserved_bytes=None, gpu_free_bytes=None))
        history = AdaptiveContinuation(.004, .3, .3, .1, stop, stop+int(reject))
        u = np.zeros((4, 5))
        u[1, 2] = delta
        state = State(.004*stop, u, np.zeros((5, 4)), .0001*stop)
        result = AdaptiveResult(state, [state.t], [], attempts=attempts, accepted_steps=stop-start,
                                attempted_steps=len(attempts), continuation=history)
        checkpoint = block / 'checkpoint.h5'
        save_checkpoint(checkpoint, model, result, config)
        row = dict(schema=1, run_id=name, config=config, job_id=str(stop), session=name+str(stop),
                   parent_sha256=parent, start_step=start, start_time=.004*start, continuation=asdict(history),
                   nodes=nodes, attempts=attempts, compute_seconds=.5, write_seconds=.125,
                   checkpoint_bytes=checkpoint.stat().st_size, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
        parent = _seal(block, row)
        start = stop
    return block


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invoke(*args, error=None):
        monkeypatch.setattr(sys, 'argv', ['report', '--run-id', 'split', '--expected-steps', '4', *args])
        if error:
            with pytest.raises(SystemExit) as exc:
                mac_restart_report.main()
            assert exc.value.code != 0
        else:
            mac_restart_report.main()
        output = capsys.readouterr()
        if error:
            assert error in output.err
        return Path(output.out.strip())

    return invoke


def test_readonly_report_matches_across_block_partitions(cli):
    _fixture('full', [4])
    _fixture('split', [2, 4])
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in Path('runs').rglob('*') if p.is_file()}
    report = cli('--compare-with', 'full', '--require-rejection')
    summary = json.loads((report / 'summary.json').read_text())
    assert summary['status'] == 'complete'
    assert summary['parameters'] == dict(run_id='split', compare_with='full', expected_steps=4,
                                         require_rejection=True)
    assert summary['analysis_path'] == 'tools/mac_restart_report.py'
    assert summary['analysis_sha256'] == sha256(Path(mac_restart_report.__file__).read_bytes()).hexdigest()
    for run in (summary, summary['comparison']['reference']):
        # A legacy producer supplied only the computation digest. Keep it unchanged.
        assert run['config']['source_sha256'] == 'a'*64 and 'source' not in run['config']
        parent = None
        for block in run['blocks']:
            path = Path('runs/mac_restart') / run['run_id'] / f"block-{block['end_step']:08d}"
            assert block['path'] == path.as_posix()
            assert block['parent_sha256'] == parent
            assert block['record_sha256'] == sha256((path/'record.json').read_bytes()).hexdigest()
            assert block['checkpoint_sha256'] == sha256((path/'checkpoint.h5').read_bytes()).hexdigest()
            parent = block['record_sha256']
    assert summary['comparison']['passed'] and summary['rejection_rate'] == .2
    assert summary['write_seconds'] == .25 and len(summary['blocks']) == 2
    assert '全部数值记录相同' in (report / 'summary.md').read_text()
    independent = cli()
    assert independent != report
    result = json.loads((independent/'summary.json').read_text())
    assert result['status'] == 'complete' and result['parameters']['compare_with'] is None
    assert result['parameters']['require_rejection'] is False and 'comparison' not in result
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in Path('runs').rglob('*') if p.is_file()}


@pytest.mark.parametrize('bad, message', [
    ('sha', '记录 SHA256'), ('parent_sha256', '父哈希'), ('checkpoint_sha256', '检查点 SHA256'),
    ('pi', 'PI 历史'), ('step', '步长不连续'), ('node', '时间、编号'), ('history', '续算历史'),
])
def test_report_refuses_damaged_history(cli, bad, message):
    block = _fixture('split', [2, 4])
    row = json.loads((block / 'record.json').read_text())
    if bad == 'sha':
        (block / 'record.json').write_bytes((block / 'record.json').read_bytes()+b' ')
    else:
        if bad == 'pi':
            row['attempts'][0]['previous_accepted_error_u'] = None
        elif bad == 'step':
            row['attempts'][0]['step'] = .003
        elif bad == 'node':
            row['nodes'][-1]['index'] = 3
        elif bad == 'history':
            row['continuation']['attempted_steps'] = 4
        else:
            row[bad] = 'f'*64
        _seal(block, row)
    cli(error=message)
    assert not Path('reports').exists()


def test_report_requires_first_rejection_when_requested(cli):
    _fixture('split', [4], reject=False)
    cli('--require-rejection', error='首次试步')


def test_comparison_reports_field_and_rejected_attempt_differences(cli):
    _fixture('split', [2, 4])
    _fixture('full', [4], delta=1e-14, reason='other')
    report = cli('--compare-with', 'full', error='attempts')
    summary = json.loads((report / 'summary.json').read_text())
    assert summary['status'] == 'failed'
    comparison = summary['comparison']
    assert comparison['max_abs_difference']['u'] == 1e-14
    assert not comparison['passed'] and not comparison['identical']['u']
