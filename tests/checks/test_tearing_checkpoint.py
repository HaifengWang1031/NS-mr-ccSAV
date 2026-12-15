"""Restart identity, natural-node history and interrupted writes."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from run_support.source import digest
from run_support.tearing import basis_digest, load_checkpoint, save_checkpoint
from solver.adaptivity import AdaptiveContinuation
from solver.fourier_legendre import ChannelSpace
from solver.fourier_legendre.tearing import TearingModel


HISTORY = AdaptiveContinuation(.013, .6, .3, .6, 19, 22)


def test_modal_identity_includes_all_tables_in_logical_order():
    model = TearingModel(ChannelSpace(3, 8, 2.4))
    original = basis_digest(model)
    for name in ('axial', 'potential', 'curl', 'eigenvalues'):
        table = np.asfortranarray(getattr(model.modes, name))
        other = SimpleNamespace(modes=replace(model.modes, **{name: table}))
        assert basis_digest(other) == original
        table.flat[0] += 1.
        assert basis_digest(other) != original


def test_latest_committed_checkpoint_and_immutable_publication(tmp_path):
    folder = tmp_path/'nodes'
    q = np.arange(12, dtype=float)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(folder, 'run', q.size)
    first = replace(HISTORY, accepted_steps=9, previous_u=.6, previous_r=None)
    save_checkpoint(folder, 'run', .1, -q, .02, first, 1)
    assert load_checkpoint(folder, 'run', q.size)[3] == first
    save_checkpoint(folder, 'run', .2, q, .04, HISTORY, 3)
    with pytest.raises(FileExistsError):
        save_checkpoint(folder, 'run', .3, -q, .05, HISTORY, 4)
    # The payload alone cannot advance the committed boundary.
    (folder/'000000000020.npz').write_bytes(b'incomplete')
    t, restored, r, history, cursor = load_checkpoint(folder, 'run', q.size)
    assert (t, r, history, cursor) == (.2, .04, HISTORY, 3)
    np.testing.assert_array_equal(restored, q, strict=True)
    with pytest.raises(ValueError, match='identity'):
        load_checkpoint(folder, 'other', q.size)
    with pytest.raises(ValueError, match='size'):
        load_checkpoint(folder, 'run', q.size+1)
    (folder/'000000000019.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_checkpoint(folder, 'run', q.size)


def test_interrupted_publication_can_only_finish_the_same_node(tmp_path):
    q = np.arange(6, dtype=float)
    save_checkpoint(tmp_path, 'run', .2, q, .04, HISTORY, 3)
    marker, = tmp_path.glob('*.sha256')
    marker.unlink()  # Simulate a stop between the two atomic links.
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path, 'run', q.size)
    with pytest.raises(FileExistsError):
        save_checkpoint(tmp_path, 'run', .2, -q, .04, HISTORY, 3)
    save_checkpoint(tmp_path, 'run', .2, q, .04, HISTORY, 3)
    np.testing.assert_array_equal(load_checkpoint(tmp_path, 'run', q.size)[1], q)


@pytest.mark.parametrize('change', [
    dict(accepted_steps=0), dict(attempted_steps=18), dict(previous_r=np.inf),
    dict(step=0.), dict(previous_error=.2), dict(previous_u=None),
])
def test_invalid_history_is_rejected_on_write_and_after_rehash(tmp_path, change):
    q = np.ones(4)
    with pytest.raises(ValueError, match='history'):
        save_checkpoint(tmp_path, 'id', .1, q, 0., replace(HISTORY, **change), 0)
    save_checkpoint(tmp_path, 'id', .1, q, 0., HISTORY, 0)
    path, = tmp_path.glob('*.npz')
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].item())
    meta['history'].update(change)
    np.savez(path, q=q, metadata=json.dumps(meta))
    path.with_suffix('.sha256').write_text(digest(path))
    with pytest.raises(ValueError, match='history'):
        load_checkpoint(tmp_path, 'id', q.size)


def test_compact_identity_binds_both_phase_order_and_rotation() -> None:
    model = TearingModel(ChannelSpace(2, 128, 2.4), compact=True)
    original = basis_digest(model)
    for name in ('blocks', 'order', 'eigenvalues'):
        table = getattr(model.modes, name).copy()
        table.flat[0] += 1
        changed = SimpleNamespace(modes=replace(model.modes, **{name: table}))
        assert basis_digest(changed) != original
