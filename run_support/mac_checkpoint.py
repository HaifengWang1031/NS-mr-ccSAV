"""Immutable HDF5 checkpoints at accepted natural nodes of a MAC integration.

Save from on_advance or a paused result. The caller supplies the same effective
configuration on restart, including source, controls and absolute endpoint.
Only the face fields, time, SAV scalar and controller history determine the
next step. Compare resumed nodes against an uninterrupted run with those controls.
"""
import json
import os
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Protocol, overload, runtime_checkable

import h5py
import numpy as np

from solver.adaptivity import AdaptiveContinuation, AdaptiveResult
from solver.core import State
from solver.mac.grid import MACGrid

from .source import digest as checksum

if TYPE_CHECKING:
    from solver.mac_ns import MACNavierStokes

_FORMAT = 'mac-natural-node-v1'


@runtime_checkable
class _ResidentMAC[T](Protocol):
    """The checkpoint boundary needs only the physical grid and paired transfers."""
    grid: MACGrid
    nu: float

    def download_state(self, state: T) -> State: ...
    def upload_state(self, state: State) -> T: ...


def _encode(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _checksum(metadata: str, state: State) -> str:
    digest = sha256(metadata.encode())
    for field in (state.u, state.v):
        digest.update(memoryview(np.ascontiguousarray(field)))
    return digest.hexdigest()


def _number(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value)


def _check_layout(grid: MACGrid, u: Any, v: Any) -> None:
    # Check HDF5 dimensions before allocating host arrays.
    for field, shape in ((u, (grid.ny, grid.nx+1)), (v, (grid.ny+1, grid.nx))):
        if field.shape != shape or field.dtype != np.float64:
            raise ValueError('Invalid MAC checkpoint field layout')


def _validate(state: State, grid: MACGrid, history: AdaptiveContinuation) -> None:
    if type(state) is not State or not _number(state.t) or not _number(state.r):
        raise ValueError('Expected a finite MAC state')
    if not isinstance(state.u, np.ndarray) or not isinstance(state.v, np.ndarray):
        raise ValueError('Invalid MAC checkpoint field')
    _check_layout(grid, state.u, state.v)
    if not np.isfinite(state.u).all() or not np.isfinite(state.v).all():
        raise ValueError('Nonfinite MAC checkpoint field')
    if np.any(state.u[:, [0, -1]]) or np.any(state.v[[0, -1], :]):
        raise ValueError('Nonzero normal velocity on MAC boundary')
    errors = (history.previous_error, history.previous_u, history.previous_r)
    if (type(history.accepted_steps) is not int or type(history.attempted_steps) is not int
            or not 0 < history.accepted_steps <= history.attempted_steps
            or not _number(history.step) or history.step <= 0
            or history.previous_error is None or history.previous_u is None
            or any(not _number(x) or x < 0 for x in errors if x is not None)
            or history.previous_error != max(history.previous_u, history.previous_r or 0.)):
        raise ValueError('Invalid MAC checkpoint continuation')


def save_checkpoint(path: Path, model: MACNavierStokes | _ResidentMAC[Any],
                    result: AdaptiveResult, config: dict[str, Any]) -> None:
    """Publish a new file atomically, without replacing a checkpoint at the same path."""
    history = result.continuation
    if (result.status not in ('paused', 'complete') or history is None
            or result.accepted_steps < 1 or history.accepted_steps < result.accepted_steps
            or history.attempted_steps < result.attempted_steps
            or not result.times or result.times[-1] != result.final.t
            or not result.attempts or not result.attempts[-1]['accepted']):
        raise ValueError('MAC checkpoint requires a successful accepted node')
    last = result.attempts[-1]
    if config.get('strict_snapshots') or last['boundary_partition'] or last['output_truncated']:
        raise ValueError('MAC checkpoint requires natural nodes')
    if (history.previous_error != last['error'] or history.previous_u != last['error_u']
            or history.previous_r != (None if np.isnan(last['error_r']) else last['error_r'])):
        raise ValueError('MAC checkpoint continuation does not match the last accepted trial')
    state = model.download_state(result.final) if isinstance(model, _ResidentMAC) else result.final
    _validate(state, model.grid, history)
    metadata = _encode({
        'format': _FORMAT, 'config': config, 'grid': asdict(model.grid), 'nu': model.nu,
        'status': result.status, 't': state.t, 'r': state.r, 'continuation': asdict(history),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.mac-') as temporary:
        with h5py.File(temporary.name, 'w') as data:
            data.attrs['metadata'] = metadata
            data.attrs['sha256'] = _checksum(metadata, state)
            data.create_dataset('u', data=state.u)
            data.create_dataset('v', data=state.v)
        os.fsync(temporary.fileno())
        # The same-directory hard link publishes the closed file only if the name is free.
        os.link(temporary.name, path)


def _read(path: Path, config: dict[str, Any],
          model: MACNavierStokes | _ResidentMAC[Any] | None = None) -> tuple[State, AdaptiveContinuation]:
    with h5py.File(path, 'r') as data:
        if set(data) != {'u', 'v'} or set(data.attrs) != {'metadata', 'sha256'}:
            raise ValueError('Invalid MAC checkpoint layout')
        metadata = data.attrs['metadata']
        try:
            info = json.loads(metadata)
            if (set(info) != {'format', 'config', 'grid', 'nu', 'status', 't', 'r', 'continuation'}
                    or info['format'] != _FORMAT or info['status'] not in ('paused', 'complete')):
                raise ValueError('Invalid MAC checkpoint format or status')
            if _encode(info['config']) != _encode(config) or config.get('strict_snapshots'):
                raise ValueError('MAC checkpoint configuration mismatch')
            grid = MACGrid(**info['grid'])
            if not _number(info['nu']) or info['nu'] <= 0:
                raise ValueError('Invalid MAC checkpoint viscosity')
            if model is not None and (grid != model.grid or info['nu'] != model.nu):
                raise ValueError('MAC checkpoint grid or viscosity mismatch')
            history = AdaptiveContinuation(**info['continuation'])
            if set(info['continuation']) != set(asdict(history)) or set(info['grid']) != set(asdict(grid)):
                raise ValueError('Incomplete MAC checkpoint metadata')
            if not all(isinstance(data.get(key, getlink=True), h5py.HardLink) for key in ('u', 'v')):
                raise ValueError('MAC checkpoint fields must be stored in this file')
            u, v = data['u'], data['v']
            _check_layout(grid, u, v)
            if u.is_virtual or v.is_virtual or u.external or v.external:
                raise ValueError('MAC checkpoint fields must be stored in this file')
            state = State(info['t'], u[...], v[...], info['r'])
            _validate(state, grid, history)
            if _checksum(metadata, state) != data.attrs['sha256']:
                raise ValueError('MAC checkpoint checksum mismatch')
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError('Invalid MAC checkpoint contents') from exc
    return state, history


def read_checkpoint(path: Path, config: dict[str, Any]) -> tuple[State, AdaptiveContinuation]:
    """Read and validate NumPy face fields without constructing a model or using CUDA."""
    return _read(path, config)


@overload
def load_checkpoint(path: Path, model: MACNavierStokes, config: dict[str, Any]) -> tuple[State, AdaptiveContinuation]: ...


@overload
def load_checkpoint[T](path: Path, model: _ResidentMAC[T], config: dict[str, Any]) -> tuple[T, AdaptiveContinuation]: ...


def load_checkpoint(path: Path, model: MACNavierStokes | _ResidentMAC[Any],
                    config: dict[str, Any]) -> tuple[Any, AdaptiveContinuation]:
    """Restore the accepted state on the supplied CPU or CUDA MAC model."""
    state, history = _read(path, config, model)
    return (model.upload_state(state) if isinstance(model, _ResidentMAC) else state), history


def committed_blocks(directory: Path) -> list[tuple[Path, dict[str, Any], str]]:
    """Validate the same immutable chain for both restart and offline analysis."""
    blocks: list[tuple[Path, dict[str, Any], str]] = []
    step, time = 0, 0.
    parent = None
    for block in sorted(directory.glob('block-*')):
        raw = (block/'record.json').read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != (block/'record.sha256').read_text().strip():
            raise ValueError(f'{block} 记录 SHA256 checksum mismatch')
        row = json.loads(raw)
        if (row['schema'] != 1 or row['run_id'] != directory.name
                or (blocks and row['config'] != blocks[0][1]['config'])):
            raise ValueError(f'{block} 配置或运行身份不一致')
        if row['parent_sha256'] != parent or row['start_step'] != step or row['start_time'] != time:
            raise ValueError(f'{block} 父哈希或续算起点不一致')
        path = block/'checkpoint.h5'
        if path.stat().st_size != row['checkpoint_bytes'] or checksum(path) != row['checkpoint_sha256']:
            raise ValueError(f'{block} 检查点 SHA256 checksum mismatch')
        step += len(row['nodes'])
        if not row['nodes'] or block.name != f'block-{step:08d}' or step != row['continuation']['accepted_steps']:
            raise ValueError(f'{block} 累计接受数不匹配')
        time, parent = row['nodes'][-1]['t'], digest
        blocks.append((path, row, digest))
    if not blocks:
        raise ValueError(f'No committed checkpoint in {directory}')
    return blocks
