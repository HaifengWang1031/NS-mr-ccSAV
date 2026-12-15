"""Immutable natural-node restarts for Fourier–Legendre tearing.

The caller's identity binds the basis, problem, solver and controls. The
numbered checksum is the commit marker. A partial write never supersedes
the previous node, and corruption of a committed node is an error.
"""
from dataclasses import asdict, fields
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zipfile import BadZipFile

import numpy as np

from solver.adaptivity import AdaptiveContinuation
from .source import digest

_FORMAT = 'tearing-modal-v1'


def basis_digest(cpu: Any) -> str:
    """Bind modal coefficients to their actual basis, including SVD signs."""
    result = sha256()
    names: tuple[str, ...] = ('axial', 'potential', 'curl', 'eigenvalues')
    if hasattr(cpu.modes, 'blocks'):
        names = ('blocks', 'order', 'eigenvalues')
    elif cpu.modes.shen is not None:
        names += ('shen',)
    for name in names:
        array = getattr(cpu.modes, name)
        result.update(f'{name}:{array.dtype.str}:{array.shape}\n'.encode())
        if array.flags.c_contiguous:
            result.update(memoryview(array))
        else:
            # Even with a strided view, copy at most one chunk in logical order.
            for block in np.nditer(array, order='C', flags=['external_loop', 'buffered'],
                                   buffersize=65536):
                result.update(memoryview(np.ascontiguousarray(block)))
    return result.hexdigest()


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _validate(identity: str, t: float, q: np.ndarray, r: float,
              history: AdaptiveContinuation, cursor: int) -> None:
    if not isinstance(identity, str) or not identity or type(cursor) is not int or cursor < 0:
        raise ValueError('Invalid tearing checkpoint identity or snapshot cursor')
    if (not _finite(t) or t <= 0 or not _finite(r) or not isinstance(q, np.ndarray)
            or q.ndim != 1 or not q.size or q.dtype != np.float64 or not np.isfinite(q).all()):
        raise ValueError('Invalid tearing checkpoint state')
    if (not isinstance(history, AdaptiveContinuation)
            or type(history.accepted_steps) is not int or type(history.attempted_steps) is not int
            or not 0 < history.accepted_steps <= history.attempted_steps
            or not _finite(history.step) or history.step <= 0
            or history.previous_error is None or history.previous_u is None
            or any(not _finite(x) or not 0 <= x <= 1 for x in
                   (history.previous_error, history.previous_u, history.previous_r) if x is not None)
            or history.previous_error != max(history.previous_u, history.previous_r or 0.)):
        raise ValueError('Invalid tearing checkpoint history')


def save_checkpoint(folder: Path, identity: str, t: float, q: np.ndarray, r: float,
                    history: AdaptiveContinuation, cursor: int) -> None:
    """Publish a host FP64 state, then its checksum, without replacing either."""
    _validate(identity, t, q, r, history, cursor)
    metadata = json.dumps(dict(format=_FORMAT, identity=identity, t=t, r=r,
                               history=asdict(history), cursor=cursor), allow_nan=False)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'{history.accepted_steps:012d}.npz'
    marker = path.with_suffix('.sha256')
    if marker.exists() or marker.is_symlink():
        raise FileExistsError(marker)
    with NamedTemporaryFile(dir=folder) as data, NamedTemporaryFile(dir=folder, mode='w') as stamp:
        np.savez(data, q=q, metadata=metadata)
        data.flush()
        os.fsync(data.fileno())
        checksum = digest(Path(data.name))
        stamp.write(checksum+'\n')
        stamp.flush()
        os.fsync(stamp.fileno())
        try:
            os.link(data.name, path)
        except FileExistsError:
            # An interrupted publication can be finished only with identical bytes.
            if path.is_symlink() or not path.is_file() or digest(path) != checksum:
                raise
        os.link(stamp.name, marker)


def load_checkpoint(folder: Path, identity: str,
                    size: int) -> tuple[float, np.ndarray, float, AdaptiveContinuation, int]:
    """Read the latest committed node. Never silently roll back a failed check."""
    marker = max(folder.glob('*.sha256'), key=lambda p: int(p.stem), default=None)
    if marker is None:
        raise FileNotFoundError(f'No committed tearing checkpoint in {folder}')
    path = marker.with_suffix('.npz')
    if (marker.is_symlink() or not marker.is_file() or path.is_symlink() or not path.is_file()
            or marker.read_text().strip() != digest(path)):
        raise ValueError('Tearing checkpoint checksum mismatch')
    try:
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != ['metadata', 'q']:
                raise ValueError('Invalid tearing checkpoint layout')
            info = json.loads(data['metadata'].item())
            if (set(info) != {'format', 'identity', 't', 'r', 'history', 'cursor'}
                    or info['format'] != _FORMAT or info['identity'] != identity):
                raise ValueError('Tearing checkpoint identity mismatch')
            if set(info['history']) != {f.name for f in fields(AdaptiveContinuation)}:
                raise ValueError('Incomplete tearing checkpoint history')
            history = AdaptiveContinuation(**info['history'])
            q = data['q']
        t, r, cursor = info['t'], info['r'], info['cursor']
        _validate(identity, t, q, r, history, cursor)
        if q.size != size or path.stem != f'{history.accepted_steps:012d}':
            raise ValueError('Tearing checkpoint size or step mismatch')
        return t, q, r, history, cursor
    except (KeyError, TypeError, OverflowError, EOFError, BadZipFile) as exc:
        raise ValueError('Invalid tearing checkpoint data') from exc
