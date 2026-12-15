"""A fresh CPU process must resume from the last committed MAC block."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from run_support.mac_checkpoint import read_checkpoint

PROJECT = Path(__file__).resolve().parents[2]


def _cli(cwd: Path, module: str, *args: str, reject: str | None = None, root: Path = PROJECT) -> None:
    command = [sys.executable, '-B', '-m', module, *args]
    env = dict(os.environ, PYTHONPATH=str(root), NUMBA_NUM_THREADS='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    output = result.stdout + result.stderr
    if reject is None:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0 and reject in output.lower(), output


def _run(cwd: Path, run_id: str, stop: int, *, size: int = 32, resume: bool = False,
         reject: str | None = None) -> None:
    args = ['--run-id', run_id, '--device', 'cpu', '--size', str(size),
            '--stop-after', str(stop), '--checkpoint-every', '6']
    if resume:
        args.append('--resume')
    _cli(cwd, 'tools.mac_restart', *args, reject=reject)


def _blocks(run: Path) -> dict[Path, tuple[bytes, int]]:
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in run.glob('block-*/*') if p.is_file()}


def test_sibling_solver_uses_the_actual_job_packages_for_restart_identity(tmp_path: Path) -> None:
    src, job = tmp_path/'src', tmp_path/'job'
    for path in (PROJECT/'solver').rglob('*.py'):
        target = src/path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for name in ('pyproject.toml', 'uv.lock', '.python-version'):
        shutil.copyfile(PROJECT/name, src/name)
    for name in ('tools/__init__.py', 'tools/mac_restart.py', 'tools/mac_restart_report.py',
                 'run_support/__init__.py', 'run_support/mac_checkpoint.py', 'run_support/source.py'):
        (job/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(PROJECT/name, job/name)
    args = ['--run-id', 'overlay', '--size', '8', '--stop-after']
    _cli(job, 'tools.mac_restart', *args, '1', root=src)
    report = job/'tools/mac_restart_report.py'
    report.write_text(report.read_text() + '\n# updated offline report\n')
    _cli(job, 'tools.mac_restart', *args, '2', '--resume', root=src)
    _cli(job, 'tools.mac_restart_report', '--run-id', 'overlay', '--expected-steps', '2', root=src)
    output, = (job/'reports/mac_restart/overlay').glob('*/summary.json')
    summary = json.loads(output.read_text())
    assert summary['analysis_sha256'] == sha256(report.read_bytes()).hexdigest()
    sources = summary['config']['source']['source_files']
    assert sources['solver/core.py'] == sha256((src/'solver/core.py').read_bytes()).hexdigest()
    checkpoint = job/'run_support/mac_checkpoint.py'
    assert sources['run_support/mac_checkpoint.py'] == sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint.write_text(checkpoint.read_text() + '\n# changed checkpoint implementation\n')
    _cli(job, 'tools.mac_restart', *args, '3', '--resume', root=src, reject='config')
    assert not (job/'runs/mac_restart/overlay/block-00000003').exists()


def test_restart_matches_uninterrupted_and_protects_committed_blocks(tmp_path: Path) -> None:
    root = tmp_path/'runs/mac_restart'
    split = root/'split'
    _run(tmp_path, 'full', 12)
    _run(tmp_path, 'split', 6)
    prefix = _blocks(split)
    assert set(prefix) == {split/'block-00000006'/name
                           for name in ('record.json', 'record.sha256', 'checkpoint.h5')}

    _run(tmp_path, 'split', 12, size=16, resume=True, reject='config')
    assert _blocks(split) == prefix
    _run(tmp_path, 'split', 12, resume=True)
    assert prefix.items() <= _blocks(split).items()

    def final(run: Path):
        block = run/'block-00000012'
        record = json.loads((block/'record.json').read_text())
        return read_checkpoint(block/'checkpoint.h5', record['config'])

    (expected, full_pi), (actual, pi) = final(root/'full'), final(split)
    assert pi.accepted_steps == 12 and pi.attempted_steps > pi.accepted_steps
    assert pi.previous_u is not None and pi.previous_r is not None
    assert pi == full_pi
    assert (actual.t, actual.r) == (expected.t, expected.r)
    np.testing.assert_array_equal(actual.u, expected.u)
    np.testing.assert_array_equal(actual.v, expected.v)

    _cli(tmp_path, 'tools.mac_restart_report', '--run-id', 'split', '--compare-with', 'full',
         '--expected-steps', '12', '--require-rejection')
    report, = (tmp_path/'reports/mac_restart/split').glob('*/summary.json')
    summary = json.loads(report.read_text())
    config = summary['config']
    source = config['source']
    assert config['source_sha256'] == source['code_sha256']
    for name in ('uv.lock', 'pyproject.toml', 'tools/mac_restart.py', 'run_support/mac_checkpoint.py'):
        assert source['source_files'][name] == sha256((PROJECT/name).read_bytes()).hexdigest()
    assert 'tools/mac_restart_report.py' not in source['source_files']
    assert not any(k.startswith('solver_gpu/') or '/cuda/' in k for k in source['source_files'])
    assert summary['analysis_sha256'] == sha256((PROJECT/'tools/mac_restart_report.py').read_bytes()).hexdigest()
    assert summary['comparison']['passed']
    assert summary['rejection_reasons'] == {'error_exceeded': pi.attempted_steps - pi.accepted_steps}

    # A valid JSON edit with a stale checksum must not trigger rollback to block 6.
    record_path = split/'block-00000012/record.json'
    record_path.write_bytes(record_path.read_bytes() + b' ')
    damaged = _blocks(split)
    _run(tmp_path, 'split', 18, resume=True, reject='checksum')
    assert _blocks(split) == damaged
