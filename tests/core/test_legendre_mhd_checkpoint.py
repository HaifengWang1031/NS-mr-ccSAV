"""A rejected trial and a fresh model must not change the resumed joint PI trajectory."""
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from run_support.legendre_mhd_checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from solver.adaptivity import AdaptiveResult, PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD, LegendreMHDState


CONFIG: dict[str, Any] = {
    'source_sha256': 'a'*64, 'force': 'none', 'scheme': 'sdirk3_mrsav', 'gamma': 1.,
    'initial_step': .04, 'end_time': .04, 'scalar_atol': 1e-4,
    'controller': {'atol': 1e-10, 'rtol': 1e-5, 'max_step': .04},
}
PARAMS: dict[str, Any] = dict(space=Space(6, 1.4, .9), nu=.025, eta=.04, linear_solver='woodbury')
Paused = tuple[LegendreMHD, LegendreMHDState, AdaptiveResult, list[LegendreMHDState]]


def _advance(model: LegendreMHD, state: LegendreMHDState, **options: Any) -> AdaptiveResult:
    return integrate_adaptive(
        model, SDIRK3MRSAV(gamma=CONFIG['gamma']), state, None, CONFIG['initial_step'],
        end_time=CONFIG['end_time'], controller=PIController(**CONFIG['controller']),
        scalar_control=ScalarErrorControl(CONFIG['scalar_atol'], CONFIG['gamma']), **options,
    )


@pytest.fixture(scope='module')
def paused() -> Paused:
    model = LegendreMHD(**PARAMS)
    x, y = model.x, model.y
    initial = model.state(0., model.project(.3*y, .1*x, -.1*y, .2*x*x), r=.05)
    nodes: list[LegendreMHDState] = []
    prefix = _advance(model, initial, retain_history=False, on_accept=nodes.append,
                      pause_requested=lambda: len(nodes) == 3)
    assert prefix.status == 'paused', prefix.error
    assert prefix.attempted_steps > prefix.accepted_steps == 3
    return model, initial, prefix, nodes


def test_restart_after_rejection_preserves_every_node_and_both_pi_histories(tmp_path: Path, paused: Paused) -> None:
    model, initial, prefix, nodes = paused
    path = tmp_path/'new'/'accepted.h5'
    save_checkpoint(path, model, prefix, CONFIG)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, prefix, CONFIG)
    assert list(path.parent.iterdir()) == [path]
    state, history = read_checkpoint(path, CONFIG)
    assert history == prefix.continuation and history.previous_r is not None
    assert (state.t, state.r) == (prefix.final.t, prefix.final.r)
    np.testing.assert_array_equal(model.vector(state), model.vector(prefix.final))

    fresh = LegendreMHD(**PARAMS)
    restored, continuation = load_checkpoint(path, fresh, CONFIG)
    resumed = nodes.copy()
    tail = _advance(fresh, restored, continuation=continuation, on_accept=resumed.append)
    continuous: list[LegendreMHDState] = []
    whole = _advance(model, initial, on_accept=continuous.append)
    assert tail.status == whole.status == 'complete'
    assert whole.attempts[0]['reason'] == 'error_exceeded'
    assert tail.continuation == whole.continuation
    for a, b in zip(resumed, continuous, strict=True):
        assert (a.t, a.r) == (b.t, b.r)
        np.testing.assert_array_equal(fresh.vector(a), model.vector(b))


def test_restart_checks_configuration_and_model_identity(tmp_path: Path, paused: Paused) -> None:
    model, _, prefix, _ = paused
    path = tmp_path/'checkpoint.h5'
    save_checkpoint(path, model, prefix, CONFIG)
    for change in ({'source_sha256': 'b'*64}, {'end_time': .05}, {'controller': {'rtol': .1}}):
        with pytest.raises(ValueError, match='configuration'):
            read_checkpoint(path, {**CONFIG, **change})
    for parameter in ({'space': Space(6)}, {'nu': .04}, {'eta': .03},
                      {'linear_solver': 'direct'}, {'tolerance': 1e-9}):
        with pytest.raises(ValueError, match='model mismatch'):
            load_checkpoint(path, LegendreMHD(**{**PARAMS, **parameter}), CONFIG)

    class OtherBoundary(LegendreMHD):
        pass

    other = OtherBoundary(**PARAMS)
    with pytest.raises(ValueError, match='homogeneous'):
        load_checkpoint(path, other, CONFIG)
    with pytest.raises(ValueError, match='homogeneous'):
        save_checkpoint(tmp_path/'other.h5', other, prefix, CONFIG)


@pytest.mark.parametrize('damage', ['magnetic', 'step', 'shape', 'history'])
def test_damaged_checkpoint_is_rejected(tmp_path: Path, paused: Paused, damage: str) -> None:
    model, _, prefix, _ = paused
    path = tmp_path/'checkpoint.h5'
    save_checkpoint(path, model, prefix, CONFIG)
    with h5py.File(path, 'r+') as data:
        if damage == 'magnetic':
            data['a'][1, 2] += .01
        elif damage == 'shape':
            del data['u']
            data['u'] = np.zeros((2, 3))
        else:
            info = json.loads(data.attrs['metadata'])
            if damage == 'step':
                info['continuation']['step'] *= .5
            else:
                del info['continuation']['previous_r']
            data.attrs['metadata'] = json.dumps(info)
    with pytest.raises(ValueError, match='checksum' if damage in ('magnetic', 'step') else 'checkpoint'):
        read_checkpoint(path, CONFIG)


def test_only_natural_accepted_nodes_are_published(tmp_path: Path, paused: Paused) -> None:
    model, _, prefix, _ = paused
    path = tmp_path/'invalid.h5'
    assert prefix.continuation is not None
    broken = replace(prefix.final, u=prefix.final.u+.1)
    for invalid in (replace(prefix, status='failed'), replace(prefix, continuation=None),
                    replace(prefix, continuation=replace(prefix.continuation, accepted_steps=0)),
                    replace(prefix, final=broken), replace(prefix, final=replace(prefix.final, r=np.nan))):
        with pytest.raises(ValueError):
            save_checkpoint(path, model, invalid, CONFIG)
    for change in ({'accepted': False}, {'output_truncated': True}, {'boundary_partition': True},
                   {'error_r': .03}, {'t': .5}):
        trial = {**prefix.attempts[-1], **change}
        with pytest.raises(ValueError):
            save_checkpoint(path, model, replace(prefix, attempts=[trial]), CONFIG)
    with pytest.raises(ValueError):
        save_checkpoint(path, model, prefix, {**CONFIG, 'strict_snapshots': True})
    assert not list(tmp_path.iterdir())
