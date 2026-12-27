"""Read-only refinement checks for the unit square with lid 16*x²*(1-x)².

Saved u, v and a are homogeneous Dirichlet coefficients in [x,y] order.
Convert to physical fields in a common orthonormal Legendre basis. Comparisons
use only matching snapshot times and normalize differences by the finer run.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legder, legvander, poly2leg
from numpy.typing import NDArray

from run_support.source import digest, source_fingerprint

Array = NDArray[np.float64]
Row = dict[str, Any]
_FIELDS = ('u', 'b', 'omega', 'j')
_WALL = -np.cos(np.linspace(0., np.pi, 321))
_LID = (1-_WALL**2)**2


@dataclass(frozen=True)
class LidRun:
    id: str
    n: int
    re: float
    rm: float
    b: float
    dt: float
    T: float
    controls: tuple[Any, ...]
    manifest: Row
    history: dict[str, Array]
    peaks: dict[str, Array]
    time: Array
    z: Array
    r: Array

    def summary(self) -> Row:
        h, info = self.history, self.manifest
        energy = h['total_energy']
        tail = energy[int(.8*(len(energy)-1)):]
        maximum = {k: float(np.abs(a).max()) for k, a in h.items() if k != 'time'}
        return dict(id=self.id, n=self.n, re=self.re, rm=self.rm, b=self.b,
                    step=info['step'], job=info['job'], integration_seconds=info['integration_seconds'],
                    maximum=maximum, sampled_speed_max=float(self.peaks['speed'].max()),
                    sampled_magnetic_max=float(self.peaks['magnetic'].max()),
                    end={k: float(a[-1]) for k, a in h.items()},
                    late_energy_min=float(tail.min()), late_energy_max=float(tail.max()),
                    dt=self.dt, T=self.T, cutoff=4*(self.n+2)//5, snapshots=[])


def same_time(a: float, b: float) -> bool:
    # Allow accumulated floating-point time drift, never interpolate a snapshot.
    return isclose(a, b, rel_tol=5e-10, abs_tol=5e-12)


def _archive(folder: Path, name: str, info: Row) -> dict[str, Array]:
    path = folder/name
    if path.is_symlink() or digest(path) != info['files'].get(name):
        raise ValueError(f'Checksum mismatch for {path}')
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    if any(a.dtype.kind not in 'iuf' or not np.isfinite(a).all() for a in data.values()):
        raise ValueError(f'Invalid numerical values in {path}')
    return data


def _output_nodes(cfg: Row, count: int) -> tuple[list[int], list[int]]:
    """Check the v1 output contract without importing the computation entry point."""
    def stride(key: str) -> int:
        k = round(cfg[key]/cfg['dt'])
        if k < 1 or not same_time(k*cfg['dt'], cfg[key]):
            raise ValueError(f'Invalid {key} in lid run')
        return k

    frames = {0, count, *range(0, count, stride('snapshot_interval'))}
    for t in (.1, .2, .5, 1., 2.):
        if t < cfg['T']:
            k = round(t/cfg['dt'])
            if not same_time(t, k*cfg['dt']):
                raise ValueError('Expected early output times on the time grid')
            frames.add(k)
    blocks = frames.union(range(0, count, stride('log_interval')))
    return sorted(frames), sorted(blocks-{0})


def read_run(folder: Path) -> LidRun:
    """Validate a completed, unforced unit-square run before reconstructing any field."""
    if folder.is_symlink() or (folder/'manifest.json').is_symlink():
        raise ValueError('Expected a regular lid run directory and manifest')
    manifest = json.loads((folder/'manifest.json').read_text())
    if (manifest.get('format') != 'legendre-mhd-lid-v1' or manifest['status'] != 'complete'
            or manifest['run_id'] != folder.name):
        raise ValueError(f'Expected a completed lid run in {folder}')
    cfg = manifest['config']
    source = manifest['source']
    if source_fingerprint(source['source_files']) != source['code_sha256']:
        raise ValueError(f'Invalid source fingerprint in {folder}')
    if (cfg['lid'] != '16*x^2*(1-x)^2'
            or cfg['wall'] != 'prescribed normal flux and natural lab Ez=0'
            or cfg['initial'] != 'steady velocity lift and uniform vertical magnetic field'
            or cfg['scheme'] not in ('sdirk3_mrsav', 'sdirk3_4t_mrsav', 'sdirk3_7m_mrsav')
            or (cfg['backend'] == 'cuda' and cfg['scheme'] != 'sdirk3_mrsav')
            or cfg.get('force') is not None):
        raise ValueError(f'Unsupported lid experiment in {folder}')
    controls = tuple(cfg[k] for k in ('re', 'rm', 'b', 'scheme', 'gamma', 'r0', 'initial', 'wall',
                                      'backend', 'linear_solver', 'tolerance', 'phase'))
    n = cfg['n']
    re, rm, b, dt, end = (cfg[k] for k in ('re', 'rm', 'b', 'dt', 'T'))
    if (type(n) is not int or n < 6 or min(re, rm, dt, end) <= 0
            or not np.isfinite([re, rm, b, dt, end]).all()):
        raise ValueError(f'Invalid lid parameters in {folder}')
    frames = _archive(folder, 'snapshots.npz', manifest)
    time, z, r = (frames[k] for k in ('time', 'z', 'r'))
    if (time.ndim != 1 or time.size < 2 or r.shape != time.shape or z.shape != (time.size, 3*n*n)
            or time[0] != 0 or not same_time(time[-1], end) or np.any(np.diff(time) <= 0)
            or np.any(z[0]) or r[0] != cfg['r0']):
        raise ValueError(f'Invalid snapshot layout or initial state in {folder}')
    h = _archive(folder, 'history.npz', manifest)
    count = round(end/dt)
    if (count != manifest['step'] or not same_time(manifest['time'], end)
            or any(v.shape != (count+1,) for v in h.values())
            or not np.allclose(h['time'], dt*np.arange(count+1), rtol=1.e-10, atol=1.e-12)
            or not same_time(h['time'][-1], end)
            or not np.allclose(h['kinetic_energy']+h['magnetic_energy'], h['total_energy'],
                               rtol=1.e-12, atol=1.e-14)):
        raise ValueError(f'Inconsistent accepted history in {folder}')
    indices, blocks = _output_nodes(cfg, count)
    if (not np.array_equal(time, h['time'][indices]) or not np.array_equal(r, h['r'][indices])):
        raise ValueError(f'Snapshots disagree with accepted nodes in {folder}')
    latest = _archive(folder, 'latest.npz', manifest)
    if (latest['step'] != count or latest['time'] != time[-1] or latest['r'] != r[-1]
            or not np.array_equal(latest['z'], z[-1])):
        raise ValueError(f'Latest state mismatch in {folder}')
    peaks = _archive(folder, 'peaks.npz', manifest)
    if (peaks['time'].ndim != 1 or not peaks['time'].size or np.any(np.diff(peaks['time']) <= 0)
            or any(v.shape != peaks['time'].shape for v in peaks.values())
            or not np.array_equal(peaks['time'], h['time'][blocks])):
        raise ValueError(f'Invalid block samples in {folder}')
    return LidRun(folder.name, n, re, rm, b, dt, end, controls, manifest, h, peaks, time, z, r)


def _differentiate(c: Array, axis: int) -> Array:
    """Physical derivative on [0,1]. P'_k contains (2i+1)P_i for k-i odd and positive."""
    src = np.moveaxis(c, axis, -1)
    out = np.zeros_like(src)
    for start in (0, 1):
        higher = src[..., start+1::2]
        out[..., start:-1:2] = np.cumsum(higher[..., ::-1], axis=-1)[..., ::-1]
    out *= 2*(2*np.arange(src.shape[-1])+1)
    return np.moveaxis(out, -1, axis)


def total_fields(z: Array, n: int, b: float) -> Array:
    """Plain Legendre coefficients, including the stationary lifts and both curls."""
    # Expand (P_i - P_{i+2})(P_j - P_{j+2}) without dense basis products.
    modes = z.reshape(3, n, n)
    plain = np.zeros((3, n+2, n+2))
    plain[:, :-2, :-2] += modes
    plain[:, 2:, :-2] -= modes
    plain[:, :-2, 2:] -= modes
    plain[:, 2:, 2:] += modes
    u, v, a = plain
    # psi = g(xi)*h(s), xi=2*x-1, s=2*y-1, h(s)=y²*(y-1).
    g = poly2leg([1., 0., -2., 0., 1.])
    h = poly2leg(np.array([-1., -1., 1., 1.])/8)
    u[:5, :3] += np.outer(g, legder(h, scl=2.))
    v[:4, :4] -= np.outer(legder(g, scl=2.), h)
    bx, by = _differentiate(a, 1), -_differentiate(a, 0)
    by[0, 0] += b
    omega = _differentiate(v, 0)-_differentiate(u, 1)
    current = _differentiate(by, 0)-_differentiate(bx, 1)
    return np.stack((u, v, bx, by, omega, current))


@lru_cache(maxsize=16)
def _wall_basis(degree: int) -> Array:
    return np.asarray(legvander(_WALL, degree), dtype=np.float64)


def _walls(c: Array, case: LidRun) -> Row:
    """Evaluate four traces directly, without constructing a 2D sampling grid."""
    basis = _wall_basis(case.n+1)
    ends = basis[[0, -1]]
    vertical = ends @ c @ basis.T
    horizontal = ends @ c.transpose(0, 2, 1) @ basis.T
    u, v, bx, by, _, j = np.concatenate((vertical, horizontal), axis=1)
    electric = j/case.rm - (u*by-v*bx)
    # At y=1 the tangential derivative of v vanishes, so u_y = -omega.
    # Integrate g(x) u_y(x,1) from ordinary Legendre moments without sampling.
    lid = poly2leg([1., 0., -2., 0., 1.])
    lid_power = -np.dot(lid/(2*np.arange(5)+1), c[4, :5].sum(axis=1))/case.re
    # Edges are left, right, bottom, top.
    u[-1] -= _LID
    return dict(lid_power=float(lid_power), wall_velocity_inf=float(np.hypot(u, v).max()),
                wall_normal_inf=float(max(np.abs(bx[:2]).max(), np.abs(by[2:]-case.b).max())),
                wall_electric_inf=float(np.abs(electric).max()))


def _norms(c: Array) -> Array:
    """L2 norms of U, B, omega and j from orthonormal coefficients."""
    squares = np.einsum('ijk,ijk->i', c, c)
    return np.sqrt(np.add.reduceat(squares, [0, 2, 4, 5]))


def _ratio(value: float, scale: float) -> float | None:
    return float(value/scale) if scale > 0 else None


def _norm_l2(field: Array) -> float:
    inverse = 1/(2*np.arange(field.shape[0])+1)
    return float(np.sqrt(inverse @ (field*field) @ inverse))


def _energy_rate(energy: Array, i: int, dt: float) -> float | None:
    """Three-point diagnostic of the continuous energy law, not an RK identity."""
    if i == 0 or len(energy) < 3:
        return None
    if i == len(energy)-1:
        return float((3*energy[i]-4*energy[i-1]+energy[i-2])/(2*dt))
    return float((energy[i+1]-energy[i-1])/(2*dt))


def _frame(case: LidRun, index: int, summary: Row) -> Array:
    c = total_fields(case.z[index], case.n, case.b)
    row = dict(time=float(case.time[index]), r=float(case.r[index]), **_walls(c, case))
    for offset, label in ((0, 'u'), (2, 'b')):
        div = _differentiate(c[offset], 0)+_differentiate(c[offset+1], 1)
        row[f'{label}_div_l2'] = float(_norm_l2(div))
    # Integral of P_i(2x-1)^2 over [0,1] is 1/(2i+1).
    scale = 1/np.sqrt(2*np.arange(case.n+2)+1)
    c *= np.outer(scale, scale)
    norms = _norms(c)
    # Reconcile total-field quadrature with analytic Parseval weights, including lifts.
    node = round(row['time']/case.dt)
    for key, expected in (('kinetic_energy', .5*norms[0]**2),
                          ('magnetic_energy', .5*norms[1]**2),
                          ('dissipation', norms[2]**2/case.re + norms[3]**2/case.rm)):
        if not isclose(expected, case.history[key][node], rel_tol=1.e-9, abs_tol=1.e-12):
            raise ValueError(f'{case.id} {key} mismatch at node {node}')
    row['dissipation'] = float(case.history['dissipation'][node])
    rate = _energy_rate(case.history['total_energy'], node, case.dt)
    row['energy_rate'] = rate
    row['balance_defect'] = (None if rate is None else
                             rate+row['dissipation']-row['lid_power'])
    row.update({f'{k}_l2': float(v) for k, v in zip(_FIELDS, norms, strict=True)})
    # Compare the response with and without the imposed mean flux in its norm.
    # Remove it in coefficient space to avoid subtracting two nearly equal energies.
    induced = c[2:4].copy()
    induced[1, 0, 0] -= case.b
    row['induced_l2'] = float(np.linalg.norm(induced.ravel()))
    if index == len(case.time)-1:
        previous = total_fields(case.z[index-1], case.n, case.b)
        changes = _norms(c - previous*np.outer(scale, scale))
        summary['last_interval'] = dict(
            start=float(case.time[index-1]), end=row['time'],
            induced_rel=_ratio(changes[1], row['induced_l2']),
            **{k+'_rel': _ratio(d, v) for k, d, v in zip(_FIELDS, changes, norms, strict=True)},
        )
    # Sum the union of the two high-degree strips directly, without cancellation.
    k = summary['cutoff']
    tails = np.hypot(_norms(c[:, k:, :]), _norms(c[:, :k, k:]))
    row.update(u_tail=_ratio(tails[0], norms[0]), b_tail=_ratio(tails[1], norms[1]),
               induced_tail=_ratio(tails[1], row['induced_l2']))
    summary['snapshots'].append(row)
    return c


def _pairs(cases: list[LidRun]) -> list[Row]:
    pairs = []
    for a, b in combinations(cases, 2):
        if a.n != b.n and isclose(a.dt, b.dt, rel_tol=1e-12):
            kind = 'space'
            coarse, fine = sorted((a, b), key=lambda c: c.n)
            levels = [c.n for c in cases if isclose(c.dt, a.dt, rel_tol=1e-12)]
            adjacent = not any(coarse.n < n < fine.n for n in levels)
            finest = fine.n == max(levels)
            if not (adjacent or finest):
                continue
        elif a.n == b.n and isclose(max(a.dt, b.dt), 2*min(a.dt, b.dt), rel_tol=1e-12):
            kind = 'time'
            coarse, fine = sorted((a, b), key=lambda c: -c.dt)
            steps = [c.dt for c in cases if c.n == a.n]
            adjacent = not any(fine.dt < dt < coarse.dt for dt in steps)
            finest = isclose(fine.dt, min(steps), rel_tol=1e-12)
        else:
            continue
        pairs.append(dict(kind=kind, coarse=coarse.id, fine=fine.id, adjacent=adjacent,
                          finest=finest, snapshots=[]))
    return pairs


def compare(runs: list[Path]) -> dict[str, Any]:
    """Return JSON-ready cases and refinement pairs. Unmatched times are skipped per pair.

    Space pairs are adjacent levels or span to the finest level at the same dt.
    Time pairs halve dt at fixed n. Undefined relative errors and tails are None.
    """
    cases = [read_run(path) for path in runs]
    return compare_cases(cases)


def compare_cases(cases: list[LidRun]) -> Row:
    """Match snapshots among checked runs with identical physical and solver settings."""
    summaries = {case.id: case.summary() for case in cases}
    if not cases or len(summaries) != len(cases):
        raise ValueError('Supply completed lid runs with distinct directory names')
    if any(c.controls != cases[0].controls for c in cases):
        raise ValueError('Expected the same solver, physical data and experiment phase')
    if len({c.manifest['source']['code_sha256'] for c in cases}) != 1:
        raise ValueError('Use a common computation source for refinement comparisons')
    if len({(c.n, c.dt) for c in cases}) != len(cases):
        raise ValueError('Duplicate resolution and step size')
    pairs = _pairs(cases)
    # Keep expanded coefficients only for the physical time currently being compared.
    events = sorted((float(t), i, j) for i, c in enumerate(cases) for j, t in enumerate(c.time))
    pos = 0
    while pos < len(events):
        time = events[pos][0]
        frames: dict[str, Array] = {}
        while pos < len(events) and same_time(time, events[pos][0]):
            _, i, j = events[pos]
            case = cases[i]
            if case.id in frames:
                raise ValueError(f'Ambiguous snapshot time {time} in {case.id}')
            frames[case.id] = _frame(case, j, summaries[case.id])
            pos += 1
        for pair in pairs:
            a, b = pair['coarse'], pair['fine']
            if a not in frames or b not in frames:
                continue
            left, right = summaries[a]['snapshots'][-1], summaries[b]['snapshots'][-1]
            delta = frames[b].copy()
            size = frames[a].shape[-1]
            delta[:, :size, :size] -= frames[a]
            row: Row = dict(time=right['time'], r_abs=abs(left['r']-right['r']))
            for key, diff in zip(_FIELDS, _norms(delta), strict=True):
                row[f'{key}_abs'] = float(diff)
                row[f'{key}_rel'] = _ratio(diff, right[f'{key}_l2'])
            # Both members have the same prescribed background, so the numerator is unchanged.
            row['induced_rel'] = _ratio(row['b_abs'], right['induced_l2'])
            pair['snapshots'].append(row)
    return dict(cases=list(summaries.values()), pairs=pairs)
