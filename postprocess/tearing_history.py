"""Validate an explicit trajectory before reporting physical-time observables."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from run_support.source import digest

History = dict[str, np.ndarray]


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _manifest(folder: Path, until: float | None) -> dict[str, Any]:
    m = json.loads((folder/'manifest.json').read_text())
    _require(m['format'] == 'tearing-v1' and m['case']['archive'] in ('validation', 'full'),
             'Expected a portable tearing trajectory')
    payload = {k: m[k] for k in ('format', 'case', 'basis', 'source', 'frame_sources')}
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    _require(checksum == m['identity'], 'Changed run identity')
    if m['status'] == 'paused':
        _require(until is not None and until <= m['time'] <= until + (m['case']['max_step'] or np.inf),
                 'Expected a validated natural stop near the requested horizon')
    else:
        _require(m['status'] == 'complete' and m['time'] == m['case']['end'], 'Incomplete trajectory')
    _require(until is None or until <= m['time'], 'Run too short')
    return m


def _check_block(f: h5py.File, b: dict[str, Any], m: dict[str, Any]) -> None:
    time = f['time'][:]
    n, count = b['accepted'], b['frames']
    k, degree = m['case']['modes']
    _require(f.attrs['identity'] == m['identity'] and time.shape == (n+1,) and
             time[0] == b['first'] and time[-1] == b['last'] and np.all(np.diff(time) > 0),
             'Wrong block time or identity')
    ok = f['attempts/accepted'][:]
    _require(ok.size == b['attempted'] and ok.sum() == n and np.array_equal(
        f['attempts/t'][:][ok], time[:-1]), 'Broken attempt timeline')
    step = f['attempts/step'][:]
    _require(np.isfinite(step).all() and np.all(step > 0) and np.all(step <= (m['case']['max_step'] or np.inf)) and
             np.allclose(time[:-1]+step[ok], time[1:], rtol=2.e-15, atol=1.e-15),
             'Inconsistent step cap or accepted step')
    for group, shape in [('nodes', (n+1,)), ('stages', (n, 4))]:
        for name, a in f[group].items():
            _require(a.shape == shape and np.isfinite(a[:]).all(), f'Invalid {group}/{name}')
    r = f['nodes/r'][1:]
    _require(np.array_equal(f['attempts/trial_r'][:][ok], r) and np.array_equal(
        f['stages/r'][:, -1], r), 'Inconsistent accepted scalar')
    idx = f['field_indices'][:]
    _require(len(f['requests']) == len(f['actual']) == count and np.all(np.diff(idx) > 0)
             and np.all((0 <= idx) & (idx < count)), 'Wrong field index')
    if m['case']['archive'] == 'full':
        _require(len(idx) == count, 'Missing full snapshot')
    for key in ('stream', 'flux'):
        a = f[key]
        _require(a.shape == (len(idx), 2*k+1, degree+4) and a.dtype == np.float64 and
                 all(np.isfinite(frame).all() for frame in a), f'Invalid {key} archive')
    if count:
        _require(all(len(a) == count and not np.isinf(a[:]).any() for a in f['measure'].values()),
                 'Missing measurements')
        for name in ('tail_k', 'tail_n'):
            tail = f['measure/'+name][:]
            _require(np.all((tail >= 0.) & (tail <= 1.)), 'Invalid tail fraction')


def read_run(folder: Path, until: float | None = None) -> tuple[dict[str, Any], History]:
    """Read complete runs, or an explicitly bounded paused prefix. Never start a solver."""
    m = _manifest(folder, until)
    case = m['case']
    parts: dict[str, list[np.ndarray]] = {}
    previous, accepted, attempted, frames, kept = 0., 0, 0, 0, 0
    k, n = case['modes']
    for i, b in enumerate(m['blocks']):
        accepted += b['accepted']
        attempted += b['attempted']
        frames += b['frames']
        name = f'block-{accepted:012d}.h5'
        _require(previous == b['first'] and b['file'] == name and digest(folder/name) == b['sha256'],
                 'Discontinuous blocks or HDF5 checksum mismatch')
        with h5py.File(folder/name) as f:
            _check_block(f, b, m)
            last_error = {prev: float(f['attempts/'+key][-1]) for prev, key in (
                ('previous_error', 'error'), ('previous_u', 'error_u'), ('previous_r', 'error_r'))}
            previous = b['last']
            kept += len(f['field_indices'])
            keys = ['time', 'r', 'actual', 'requests', 'attempts/step', 'attempts/accepted']
            for group in ('nodes', 'stages', 'measure'):
                if group in f:
                    keys += [group+'/'+key for key in f[group]]
            for key in keys:
                drop = i > 0 and (key == 'time' or key.startswith('nodes/'))
                if drop:
                    _require(np.isclose(parts[key][-1][-1], f[key][0], rtol=1.e-13, atol=1.e-15),
                             f'Changed {key} at restart')
                parts.setdefault(key, []).append(f[key][int(drop):])
        ck = folder/'checkpoints'/f'{accepted:012d}.npz'
        _require(digest(ck) == ck.with_suffix('.sha256').read_text().strip(),
                 'Checkpoint checksum mismatch')
        with np.load(ck, allow_pickle=False) as state:
            info = json.loads(state['metadata'].item())
            q = state['q']
            _require(q.shape == (2*(2*k+1)*n,) and q.dtype == np.float64 and np.isfinite(q).all()
                     and np.isclose(.5*np.dot(q, q), parts['nodes/total_energy_integral'][-1][-1],
                                    rtol=1.e-12, atol=1.e-14), 'Mismatched checkpoint energy')
            control = info['history']
            _require(info['identity'] == m['identity'] and info['t'] == previous and
                     info['cursor'] == frames and control['attempted_steps'] == attempted and
                     all(control[key] == val for key, val in last_error.items()) and
                     0 < control['step'] <= (case['max_step'] or np.inf) and
                     control['accepted_steps'] == accepted and info['r'] == parts['nodes/r'][-1][-1],
                     'Inconsistent checkpoint')
    data = {k: np.concatenate(v) for k, v in parts.items()}
    time, requested, samples = data['time'], data['requests'], data['actual']
    expected = np.asarray(case['requests'])
    _require((previous, accepted, len(data['attempts/step']), len(samples)) ==
             (m['time'], m['accepted'], m['attempts'], m['frames']) and
             np.array_equal(requested, expected[expected <= previous]), 'Wrong run totals or requests')
    right = np.searchsorted(time, requested)
    left = np.maximum(right-1, 0)
    nearest = np.where(time[left] == samples, left, right)
    _require(np.array_equal(samples, time[nearest]) and
             np.all(abs(samples-requested) <= np.minimum(abs(time[left]-requested), abs(time[right]-requested))) and
             np.array_equal(data['r'], data['nodes/r'][nearest]),
             'Snapshot differs from nearest accepted node')
    if m['status'] == 'paused':
        _require(until is not None and time[-2] < until, 'Paused beyond the requested final step')
    selection = requested <= (m['time'] if until is None else until)
    history = {'requested': requested[selection], 'time': samples[selection]}
    h = case['physical']['half_height']
    for key, values in data.items():
        group, _, name = key.partition('/')
        if group == 'measure':
            history[name] = values[selection]
        if group == 'nodes':
            factor = {'divergence_inf': h*h, 'magnetic_divergence_inf': h*h,
                      'centerline_velocity': h, 'core_normal_rms': h, 'core_magnetic_energy': h*h}
            history[name] = values[nearest[selection]] / factor.get(name, 1.)
    summary = _summary(m, data, kept)
    summary['compared_until'] = float(history['requested'][-1])
    end = int(nearest[selection][-1])
    summary['node_sha256'] = hashlib.sha256(time[:end+1].astype('<f8').tobytes()).hexdigest()
    return summary, history


def _summary(m: dict[str, Any], data: History, kept: int) -> dict[str, Any]:
    case = m['case']
    h = case['physical']['half_height']
    time, energy = data['time'], data['nodes/total_energy_integral']
    dissipation = data['nodes/total_dissipation_integral']
    budget = np.diff(energy)+np.diff(time)*.5*(dissipation[1:]+dissipation[:-1])
    accepted = data['attempts/accepted']
    steps = data['attempts/step'][accepted]

    def maximum(*keys: str) -> float:
        return max(float(np.abs(data[k]).max()) for k in keys)

    div = maximum('nodes/divergence_inf', 'nodes/magnetic_divergence_inf', 'stages/divergence_inf')/h**2
    residual = maximum('stages/residual', 'stages/scalar_residual', 'stages/continuity_residual')
    scalar = maximum('nodes/r')
    _require(div < 1.e-10 and residual < 1.e-10 and scalar <= case['r_limit'],
             f'Failed numerical checks: divergence {div}, residual {residual}, scalar {scalar}')
    _require(np.all(energy > 0.) and np.all(dissipation >= 0.) and energy[-1] < energy[0],
             'Invalid unforced energy history')
    return dict(id=m['identity'], status=m['status'], resolution=case['resolution'],
                time_level=case['time_level'], modes=case['modes'], backend=case['backend'],
                scheme=case['scheme'], gamma=case['gamma'], scalar_limit=case['r_limit'],
                physical=case['physical'], rtol=case['controller']['rtol'], cap=case['max_step'],
                source=m['source']['code_sha256'], frame_sources=m['frame_sources'],
                jobs=[l['job'] for l in m['launches']], time=float(time[-1]),
                accepted=m['accepted'], rejected=m['attempts']-m['accepted'],
                frames=m['frames'], stored=kept, checkpoints=len(m['blocks']),
                integration_s=sum(b['seconds'] for b in m['blocks']),
                setup_s=sum(l['setup'] for l in m['launches']),
                max_step=float(steps.max()), at_cap=int(np.count_nonzero(steps == case['max_step'])),
                max_r=scalar, residual=residual, divergence=div,
                energy_initial=float(energy[0]), energy_final=float(energy[-1]),
                max_energy_increment=float(np.diff(energy).max()),
                max_budget_defect=float(np.abs(np.cumsum(budget)).max()),
                max_sample_offset=float(np.abs(data['actual']-data['requests']).max()),
                max_tail_k=maximum('measure/tail_k'), max_tail_n=maximum('measure/tail_n'))
