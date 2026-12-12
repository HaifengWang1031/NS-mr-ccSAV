"""A nonzero unforced MAC trajectory must survive a natural-node restart exactly."""
from dataclasses import replace
import json
from typing import Any

import h5py
import numpy as np
import pytest

from run_support.mac_checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.mac.grid import MACGrid
from solver.mac_ns import MACNavierStokes
from solver.schemes.registry import make_scheme
from tests.references.mac import initial_velocity


CONFIG: dict[str, Any] = {
    'source_sha256': 'a'*64, 'nu': .02, 'gamma': 1., 'end_time': .1,
    'controller': {'atol': 1e-11, 'rtol': 1e-7, 'max_step': .025},
}


def _advance(model, state, **options):
    return integrate_adaptive(
        model, make_scheme('sdirk3_mrsav', CONFIG['gamma']), state, None, .025,
        end_time=CONFIG['end_time'], controller=PIController(**CONFIG['controller']),
        scalar_control=ScalarErrorControl(1e-4, CONFIG['gamma']), **options,
    )


@pytest.fixture
def paused():
    grid = MACGrid(7, 5, 1.2, .9)
    model = MACNavierStokes(grid, CONFIG['nu'])
    initial = model.state(0., initial_velocity(grid, .04), .001)
    nodes = []
    prefix = _advance(model, initial, retain_history=False,
                      on_advance=lambda result: nodes.append(result.final.t),
                      pause_requested=lambda: len(nodes) == 3)
    assert prefix.status == 'paused', prefix.error
    assert prefix.attempted_steps > prefix.accepted_steps
    return model, initial, prefix, nodes


def test_mac_checkpoint_restores_natural_nodes_and_joint_pi(tmp_path, paused):
    model, initial, prefix, nodes = paused
    path = tmp_path/'accepted.h5'
    save_checkpoint(path, model, prefix, CONFIG)
    state, history = read_checkpoint(path, CONFIG)
    assert history == prefix.continuation and history.previous_r is not None
    assert (state.t, state.r) == (prefix.final.t, prefix.final.r)
    np.testing.assert_array_equal(state.u, prefix.final.u)
    np.testing.assert_array_equal(state.v, prefix.final.v)

    fresh = MACNavierStokes(model.grid, model.nu)
    restored, continuation = load_checkpoint(path, fresh, CONFIG)
    tail = _advance(fresh, restored, continuation=continuation)
    whole = _advance(model, initial)
    assert tail.status == whole.status == 'complete'
    assert nodes + tail.times[1:] == whole.times[1:]
    assert tail.continuation == whole.continuation
    assert tail.final.r == whole.final.r
    np.testing.assert_array_equal(tail.final.u, whole.final.u)
    np.testing.assert_array_equal(tail.final.v, whole.final.v)


def test_public_state_transfers_and_immutable_publication(tmp_path, paused):
    model, _, prefix, _ = paused
    transfers = []

    class TransferModel:
        grid, nu = model.grid, model.nu

        def download_state(self, resident):
            transfers.append('download')
            return resident

        def upload_state(self, host):
            transfers.append('upload')
            return host

    device = TransferModel()
    path = tmp_path/'new'/'checkpoint.h5'
    save_checkpoint(path, device, replace(prefix, status='complete'), CONFIG)
    state, history = load_checkpoint(path, device, CONFIG)
    assert transfers == ['download', 'upload']
    assert history == prefix.continuation and state.r == prefix.final.r
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, prefix, CONFIG)
    assert list(path.parent.iterdir()) == [path] and path.read_bytes() == original


def test_checkpoint_rejects_changed_configuration_and_model(tmp_path, paused):
    model, _, prefix, _ = paused
    path = tmp_path/'checkpoint.h5'
    save_checkpoint(path, model, prefix, CONFIG)
    with pytest.raises(ValueError, match='configuration'):
        read_checkpoint(path, {**CONFIG, 'source_sha256': 'b'*64})
    with pytest.raises(ValueError, match='viscosity'):
        load_checkpoint(path, MACNavierStokes(model.grid, .04), CONFIG)


@pytest.mark.parametrize('damage', ['field', 'history', 'shape', 'status', 'format'])
def test_checkpoint_rejects_corruption(tmp_path, paused, damage):
    model, _, prefix, _ = paused
    path = tmp_path/'checkpoint.h5'
    save_checkpoint(path, model, prefix, CONFIG)
    with h5py.File(path, 'r+') as data:
        if damage == 'field':
            data['u'][2, 2] += .01
        elif damage == 'shape':
            del data['v']
            data['v'] = np.zeros((2, 3))
        else:
            info = json.loads(data.attrs['metadata'])
            if damage == 'history':
                info['continuation']['step'] *= .5
            else:
                info[damage] = 'failed' if damage == 'status' else 'unknown'
            data.attrs['metadata'] = json.dumps(info)
    with pytest.raises(ValueError, match='checksum' if damage in ('field', 'history') else 'checkpoint'):
        read_checkpoint(path, CONFIG)


@pytest.mark.parametrize('damage', ['failed', 'history', 'counter', 'boundary', 'nonfinite', 'layout', 'trial'])
def test_invalid_node_is_never_published(tmp_path, paused, damage):
    model, _, prefix, _ = paused
    path = tmp_path/'checkpoint.h5'
    if damage == 'failed':
        prefix.status = 'failed'
    elif damage == 'history':
        prefix.continuation = None
    elif damage == 'counter':
        prefix.continuation = replace(prefix.continuation, attempted_steps=0)
    elif damage == 'boundary':
        prefix.final.v[0, 2] = 1.
    elif damage == 'layout':
        prefix.final = replace(prefix.final, u=prefix.final.u.ravel())
    elif damage == 'trial':
        prefix.attempts[-1]['accepted'] = False
    else:
        prefix.final.u[2, 2] = np.inf
    with pytest.raises(ValueError):
        save_checkpoint(path, model, prefix, CONFIG)
    assert not list(tmp_path.iterdir())
