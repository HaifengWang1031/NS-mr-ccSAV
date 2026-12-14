"""Immutable accepted-node checkpoints for the homogeneous CPU Legendre MHD model.

Supply the same complete JSON configuration on save and restart, including the
source, force, scheme, controls and absolute endpoint. Only coefficients and
controller history are carried between models. Linear factors are rebuilt.
"""
from dataclasses import asdict
from hashlib import sha256
import json
from math import isclose, isfinite, isnan
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import h5py
import numpy as np

from solver.adaptivity import AdaptiveContinuation, AdaptiveResult
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD, LegendreMHDState


_FORMAT = 'legendre-mhd-natural-node-v1'
_FIELDS = ('u', 'v', 'a')
_PARAMETERS = ('space', 'nu', 'eta', 'linear_solver', 'tolerance')


def _encode(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _checksum(metadata: str, state: LegendreMHDState) -> str:
    digest = sha256(metadata.encode())
    for field in (state.u, state.v, state.a):
        digest.update(memoryview(np.ascontiguousarray(field)))
    return digest.hexdigest()


def _parameters(model: LegendreMHD) -> dict[str, Any]:
    if type(model) is not LegendreMHD:
        raise ValueError('Checkpoint requires the homogeneous LegendreMHD model')
    return dict(space=asdict(model.space), nu=model.nu, eta=model.eta,
                linear_solver=model.linear_solver, tolerance=model.tolerance)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _check_metadata(info: dict[str, Any], config: dict[str, Any]) -> tuple[Space, AdaptiveContinuation]:
    keys = {'format', 'status', 'config', 't', 'r', 'continuation', *_PARAMETERS}
    if (set(info) != keys or info['format'] != _FORMAT or info['status'] not in ('paused', 'complete')
            or not _finite(info['t']) or not _finite(info['r'])):
        raise ValueError('Invalid Legendre MHD checkpoint metadata')
    if (not isinstance(config, dict) or not config or config.get('strict_snapshots')
            or _encode(info['config']) != _encode(config)
            or any(key in config and config[key] != info[key] for key in _PARAMETERS)):
        raise ValueError('Legendre MHD checkpoint configuration mismatch')
    space = Space(**info['space'])
    coefficients = (space.lx, space.ly, info['nu'], info['eta'], info['tolerance'])
    if (set(info['space']) != set(asdict(space)) or type(space.size) is not int or space.size < 3
            or info['linear_solver'] not in ('direct', 'woodbury')
            or any(not _finite(c) or c <= 0 for c in coefficients)):
        raise ValueError('Invalid Legendre MHD checkpoint parameters')
    history = AdaptiveContinuation(**info['continuation'])
    errors = history.previous_error, history.previous_u, history.previous_r
    if (set(info['continuation']) != set(asdict(history))
            or not _finite(history.step) or history.step <= 0
            or type(history.accepted_steps) is not int or type(history.attempted_steps) is not int
            or not 0 < history.accepted_steps <= history.attempted_steps
            or history.previous_u is None or history.previous_error is None
            or any(not _finite(v) or v < 0 for v in errors if v is not None)
            or history.previous_error != max(history.previous_u, history.previous_r or 0.)):
        raise ValueError('Invalid Legendre MHD checkpoint continuation')
    return space, history


def _check_layout(field: Any, space: Space) -> None:
    if field.shape != (space.size, space.size) or field.dtype != np.float64:
        raise ValueError('Invalid Legendre MHD checkpoint field layout')


def _accepted_history(result: AdaptiveResult) -> AdaptiveContinuation:
    history = result.continuation
    if (result.status not in ('paused', 'complete') or type(result.final) is not LegendreMHDState
            or history is None or not 0 < result.accepted_steps <= result.attempted_steps
            or history.accepted_steps < result.accepted_steps
            or history.attempted_steps-history.accepted_steps < result.attempted_steps-result.accepted_steps
            or not result.times or result.times[-1] != result.final.t
            or not result.attempts or result.attempts[-1]['accepted'] is not True):
        raise ValueError('Checkpoint requires an accepted Legendre MHD node')
    last = result.attempts[-1]
    if last['boundary_partition'] or last['output_truncated']:
        raise ValueError('Checkpoint requires a natural node')
    scalar_error = float(last['error_r'])
    if (not isclose(float(last['t'])+float(last['step']), result.final.t, rel_tol=2e-15)
            or history.previous_error != last['error'] or history.previous_u != last['error_u']
            or history.previous_r != (None if isnan(scalar_error) else scalar_error)):
        raise ValueError('Checkpoint continuation does not match the accepted trial')
    return history


def save_checkpoint(path: Path, model: LegendreMHD, result: AdaptiveResult, config: dict[str, Any]) -> None:
    """Publish a new HDF5 file from on_advance or a successfully paused/finished result."""
    params = _parameters(model)
    history = _accepted_history(result)
    state = result.final
    info = dict(format=_FORMAT, config=config, status=result.status, t=state.t, r=state.r,
                continuation=asdict(history), **params)
    _check_metadata(info, config)
    for field in (state.u, state.v, state.a):
        if not isinstance(field, np.ndarray):
            raise ValueError('Expected Legendre MHD coefficient arrays')
        _check_layout(field, model.space)
    model.stage_divergences(model.vector(state))
    metadata = _encode(info)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.legendre-mhd-') as temporary:
        with h5py.File(temporary.name, 'w') as data:
            data.attrs['metadata'] = metadata
            data.attrs['sha256'] = _checksum(metadata, state)
            for key in _FIELDS:
                data.create_dataset(key, data=getattr(state, key))
        os.fsync(temporary.fileno())
        # Same-directory publication fails atomically if another writer got there first.
        os.link(temporary.name, path)


def _read(path: Path, config: dict[str, Any],
          model: LegendreMHD | None) -> tuple[LegendreMHDState, AdaptiveContinuation]:
    with h5py.File(path, 'r') as data:
        if set(data) != set(_FIELDS) or set(data.attrs) != {'metadata', 'sha256'}:
            raise ValueError('Invalid Legendre MHD checkpoint layout')
        metadata = data.attrs['metadata']
        try:
            info = json.loads(metadata)
            space, history = _check_metadata(info, config)
            if model is not None and _parameters(model) != {k: info[k] for k in _PARAMETERS}:
                raise ValueError('Legendre MHD checkpoint model mismatch')
            # Inspect all three tables before allocating any field from disk.
            for key in _FIELDS:
                if not isinstance(data.get(key, getlink=True), h5py.HardLink):
                    raise ValueError('Checkpoint fields must be local')
                field = data[key]
                if not isinstance(field, h5py.Dataset) or field.is_virtual or field.external:
                    raise ValueError('Expected local checkpoint datasets')
                _check_layout(field, space)
            state = LegendreMHDState(info['t'], data['u'][...], data['v'][...], data['a'][...], info['r'])
            if _checksum(metadata, state) != data.attrs['sha256']:
                raise ValueError('Legendre MHD checkpoint checksum mismatch')
            if not all(np.isfinite(f).all() for f in (state.u, state.v, state.a)):
                raise ValueError('Nonfinite Legendre MHD checkpoint field')
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError('Invalid Legendre MHD checkpoint contents') from exc
    return state, history


def read_checkpoint(path: Path, config: dict[str, Any]) -> tuple[LegendreMHDState, AdaptiveContinuation]:
    """Validate and read a checkpoint without constructing a model or its solvers."""
    return _read(path, config, None)


def load_checkpoint(path: Path, model: LegendreMHD,
                    config: dict[str, Any]) -> tuple[LegendreMHDState, AdaptiveContinuation]:
    """Check model identity and both divergence constraints before restarting."""
    state, history = _read(path, config, model)
    model.stage_divergences(model.vector(state))
    return state, history
