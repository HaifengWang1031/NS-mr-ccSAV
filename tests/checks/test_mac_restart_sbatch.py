"""Exercise the launch script without Slurm, CUDA or a numerical solve."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2]/'tools/mac_restart.sbatch'

# Resolve the same packages as the real commands and leave a trace in the job directory.
_COMMAND = """
from pathlib import Path
import sys
from run_support import mac_checkpoint

with Path('calls').open('a') as log:
    print(__file__, mac_checkpoint.__file__, *sys.argv[1:], file=log)
"""


def _package(root: Path, name: str) -> None:
    directory = root/name
    directory.mkdir()
    (directory/'__init__.py').touch()
    files = ('mac_restart', 'mac_restart_report') if name == 'tools' else ('mac_checkpoint', 'source')
    for module in files:
        code = _COMMAND if name == 'tools' else ''
        (directory/f'{module}.py').write_text(f'# {root.name}/{module}\n{code}')


def _launch(script: Path, job: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', str(script), 'verify', 'test'], cwd=job,
        env=dict(os.environ, SLURM_JOB_ID='123'), text=True, capture_output=True, timeout=30,
    )


@pytest.mark.parametrize('layout', ['checkout', 'sibling', 'tools-overlay', 'support-overlay', 'both-overlaid'])
def test_launch_hashes_executed_modules_and_keeps_job_directory(tmp_path: Path, layout: str) -> None:
    src = tmp_path/'src'
    (src/'solver').mkdir(parents=True)
    python = src/'.venv/bin/python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    _package(src, 'tools')
    _package(src, 'run_support')
    # Slurm runs a copy of the script outside the original tools directory.
    script = tmp_path/'slurm_script'
    shutil.copyfile(SCRIPT, script)
    job = src
    if layout != 'checkout':
        job = tmp_path/'job'
        job.mkdir()
        manifest = ''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(src)}\n'
                           for p in src.rglob('*.py'))
        (tmp_path/'source.sha256').write_text(manifest)
    if layout in ('tools-overlay', 'both-overlaid'):
        _package(job, 'tools')
    if layout in ('support-overlay', 'both-overlaid'):
        _package(job, 'run_support')

    result = _launch(script, job)
    assert result.returncode == 0, result.stdout + result.stderr
    tools = (job if (job/'tools').exists() else src)/'tools'
    support = (job if (job/'run_support').exists() else src)/'run_support'
    for path in (script, tools/'mac_restart.py', tools/'mac_restart_report.py',
                 support/'source.py', support/'mac_checkpoint.py'):
        assert f'{sha256(path.read_bytes()).hexdigest()}  {path}' in result.stdout
    calls = (job/'calls').read_text().splitlines()
    assert len(calls) == 4
    for line, module in zip(calls, ['mac_restart']*3 + ['mac_restart_report'], strict=True):
        assert line.startswith(f'{tools}/{module}.py {support}/mac_checkpoint.py ')
    assert '--resume' in calls[2] and '--compare-with test-full' in calls[3]

    if layout == 'sibling':
        (src/'tools/mac_restart.py').write_text('# changed')
        assert _launch(script, job).returncode != 0
        assert (job/'calls').read_text().splitlines() == calls
