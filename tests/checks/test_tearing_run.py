"""Run the tearing CLI in fresh CPU processes across a natural-node pause."""
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from run_support.source import digest
from run_support.tearing import load_checkpoint


def _run(folder: Path, *args: str, reject: str | None = None) -> None:
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    cmd = [sys.executable, '-B', '-m', 'tools.tearing', '--directory', str(folder),
           '--resolution', 'S0', '--backend', 'cpu', '--end', '1.2', *args]
    result = subprocess.run(cmd, cwd=folder.parent, env=env, capture_output=True, text=True, timeout=90)
    output = result.stdout + result.stderr
    if reject is None:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0 and reject in output.lower(), output


def _trajectory(folder: Path, manifest: dict) -> dict[str, np.ndarray]:
    """Join only physical and numerical records. Exclude process-local timings."""
    parts: dict[str, list[np.ndarray]] = {}
    for i, block in enumerate(manifest['blocks']):
        path = folder/block['file']
        assert digest(path) == block['sha256']
        with h5py.File(path) as data:
            assert data.attrs['identity'] == manifest['identity']
            keys = ['time', 'requests', 'actual', 'q', 'r', 'flux']
            for group in ('nodes', 'stages', 'attempts'):
                keys.extend(f'{group}/{key}' for key in data[group] if key != 'elapsed_seconds')
            for key in keys:
                # The previous final node also starts the next block.
                skip = int(i > 0 and (key == 'time' or key.startswith('nodes/')))
                parts.setdefault(key, []).append(data[key][skip:])
    return {key: np.concatenate(values) for key, values in parts.items()}


def test_cross_process_restart_recovers_pending_block_and_matches_continuous(tmp_path: Path):
    whole, split = tmp_path/'whole', tmp_path/'split'
    _run(whole)
    _run(split, '--pause-at', '.001')
    path = split/'manifest.json'
    prefix = json.loads(path.read_text())
    assert prefix['status'] == 'paused' and .001 < prefix['time'] < 1.
    block, = prefix['blocks']
    # Recreate a stop just after the checksum commit but before manifest publication.
    pending = {key: value for key, value in prefix.items()
               if key not in ('time', 'accepted', 'attempts', 'frames')}
    pending.update(status='running', blocks=[])
    path.write_text(json.dumps(pending))
    _run(split, '--resume')
    resumed = json.loads(path.read_text())
    baseline = json.loads((whole/'manifest.json').read_text())
    assert resumed['status'] == baseline['status'] == 'complete'
    assert resumed['blocks'][0] == block and len(resumed['blocks']) == 2
    assert resumed['launches'][1]['t'] == prefix['time']
    for key in ('identity', 'time', 'accepted', 'attempts', 'frames'):
        assert resumed[key] == baseline[key]
    expected, actual = _trajectory(whole, baseline), _trajectory(split, resumed)
    assert expected.keys() == actual.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
    np.testing.assert_array_equal(actual['requests'], [0., 1., 1.2])
    times = actual['time']
    np.testing.assert_array_equal(actual['actual'], [times[np.argmin(abs(times-t))] for t in actual['requests']])
    t, q, r, history, cursor = load_checkpoint(split/'checkpoints', resumed['identity'], actual['q'].shape[1])
    assert (t, r, cursor) == (1.2, actual['r'][-1], 3)
    assert (history.accepted_steps, history.attempted_steps) == (len(times)-1, len(actual['attempts/t']))
    np.testing.assert_array_equal(q, actual['q'][-1])


def test_resume_refuses_changed_controls_and_corrupted_block(tmp_path: Path):
    folder = tmp_path/'paused'
    _run(folder, '--pause-at', '.001')
    manifest = folder/'manifest.json'
    saved = manifest.read_bytes()
    _run(folder, '--resume', '--max-step', '.01', reject='incompatible')
    assert manifest.read_bytes() == saved
    altered = json.loads(saved)
    altered['basis'] = '0'*64  # A stale identity alone cannot authorize these coordinates.
    manifest.write_text(json.dumps(altered))
    _run(folder, '--resume', reject='incompatible')
    manifest.write_bytes(saved)
    block, = folder.glob('block-*.h5')
    with block.open('ab') as stream:
        stream.write(b'damaged')
    _run(folder, '--resume', reject='checksum')
    assert manifest.read_bytes() == saved
