"""Separate secondary island and current-sheet tracks in physical coordinates."""
from __future__ import annotations

from typing import Any

import numpy as np

from .tearing_history import History


def distance(x: Any, y: Any, period: float) -> Any:
    return abs((x-y+.5*period) % period-.5*period)


def _segments(valid: np.ndarray, links: np.ndarray) -> np.ndarray:
    """Zero means unavailable. A new branch starts at each gap or broken link."""
    starts = valid & ~np.r_[False, links & valid[1:] & valid[:-1]]
    return np.where(valid, np.cumsum(starts), 0)


def branches(h: History, period: float) -> None:
    """Annotate independently selected features. Never bridge missing data."""
    elapsed = np.diff(h['time']) > 0

    def shifts(key: str) -> np.ndarray:
        return distance(h[key][1:], h[key][:-1], period)

    valid = np.isfinite(h['secondary_depth']) & np.isfinite(h['secondary_width'])
    links = elapsed & (shifts('secondary_o') <= .65)
    h['island_track'] = _segments(valid, links)
    h['pair_track'] = _segments(valid, links & (shifts('secondary_x') <= .65))
    radius = np.minimum(np.nan_to_num(h['saddle_spacing'], nan=period)*.5, .65)
    valid = np.isfinite(h['sheet_width_16x']) & np.isfinite(h['current_saddle_x'])
    links = elapsed & (shifts('current_saddle_x') <= np.minimum(radius[1:], radius[:-1]))
    links &= (shifts('current_peak_x') <= .65) & (np.diff(np.sign(h['signed_current'])) == 0)
    links &= (np.abs(np.diff(h['current_peak_y'])) <= .25)
    h['sheet_track'] = _segments(valid, links)


def peak(h: History, key: str, mask: np.ndarray, track: str | None = None) -> dict[str, Any] | None:
    """Report sample extrema and whether they have a same-branch neighbor on both sides."""
    candidates = np.flatnonzero(mask & np.isfinite(h[key]))
    if not candidates.size:
        return None
    i = int(candidates[h[key][candidates].argmax()])
    interior = 0 < i < len(mask)-1 and mask[i-1] and mask[i+1]
    if track:
        interior = interior and h[track][i] > 0 and np.all(h[track][i-1:i+2] == h[track][i])
    event = dict(time=float(h['time'][i]), requested=float(h['requested'][i]),
                 value=float(h[key][i]), interior=bool(interior))
    if track:
        event.update(track=int(h[track][i]))
    if key.startswith('secondary'):
        event.update(o=float(h['secondary_o'][i]), x=float(h['secondary_x'][i]),
                     candidates=int(h['secondary_near_candidates'][i]))
    return event


def events(h: History, period: float) -> dict[str, Any]:
    """Measure the first secondary O track and retain counts of later detections."""
    branches(h, period)
    span = h['requested'] <= 220.
    first = span & (h['island_track'] == 1)
    out: dict[str, Any] = {'secondary_frames': int(first.sum()),
                           'secondary_tracks': int(h['island_track'][span].max()),
                           'sheet_tracks': int(h['sheet_track'][span].max())}
    if first.any():
        out.update(first=float(h['time'][first][0]), last=float(h['time'][first][-1]))
    for key in ('secondary_depth', 'secondary_width'):
        out[key] = peak(h, key, first, 'pair_track')
    for key in ('kinetic_energy_integral', 'ohmic_dissipation_integral', 'peak_current'):
        out[key] = peak(h, key, span, 'sheet_track' if key == 'peak_current' else None)
    return out


def compare(a: dict[str, Any], b: dict[str, Any], ha: History, hb: History,
            period: float) -> dict[str, Any]:
    """Compare two event tables and fixed-time thin-sheet samples on matched branches."""
    checks: dict[str, Any] = {}
    for key, limit in [('kinetic_energy_integral', .01), ('secondary_depth', .02), ('secondary_width', .02)]:
        p, q = a[key], b[key]
        if not p or not q or not q['value']:
            checks[key] = dict(passed=False, reason='missing peak')
            continue
        change = abs(p['value']/q['value']-1.)
        shift = abs(p['time']-q['time'])
        same = p['interior'] and q['interior']
        if key.startswith('secondary'):
            same = (same and p['candidates'] == q['candidates'] == 1 and
                    all(distance(p[c], q[c], period) <= .65 for c in ('o', 'x')))
        checks[key] = dict(relative=change, limit=limit, shift=shift, comparable=same,
                           passed=bool(same and change < limit and shift < .5))
    for target in (202., 205.):
        checks[f'sheet_{target:g}'] = _sheet_change(ha, hb, target, period)
    return {'passed': all(x['passed'] for x in checks.values()), 'checks': checks}


def _sheet_change(a: History, b: History, target: float, period: float) -> dict[str, Any]:
    """Interpolate only over an unbroken pair of samples bracketing the same physical time."""
    samples = []
    for h in (a, b):
        t = h['time']
        i = int(t.searchsorted(target))
        if not 0 < i < len(t) or h['sheet_track'][i] == 0 or h['sheet_track'][i-1] != h['sheet_track'][i]:
            return dict(passed=False, reason='unmatched or interrupted current sheet')
        pair = slice(i-1, i+1)
        width = h['sheet_width_16x'][pair]
        if not np.all(np.abs(h['sheet_width_8x'][pair]/width-1.) < .01):
            return dict(passed=False, reason='uncertain half-height crossings')
        samples.append((float(np.interp(target, t[pair], width)), i))
    (v, i), (w, j) = samples
    def at(h: History, key: str, index: int) -> float:
        left, right = h[key][index-1:index+1]
        d = right-left
        if key.endswith('_x'):
            d = (d+.5*period) % period-.5*period
        t0, t1 = h['time'][index-1:index+1]
        return float(left+d*(target-t0)/(t1-t0))

    radius = min([.65] + [float(h['saddle_spacing'][k])/2 for h, idx in ((a, i), (b, j))
                          for k in (idx-1, idx) if np.isfinite(h['saddle_spacing'][k])])
    same = (distance(at(a, 'current_saddle_x', i), at(b, 'current_saddle_x', j), period) <= radius
            and distance(at(a, 'current_peak_x', i), at(b, 'current_peak_x', j), period) <= .65
            and abs(at(a, 'current_peak_y', i)-at(b, 'current_peak_y', j)) <= (v+w)/2
            and np.sign(a['signed_current'][i]) == np.sign(b['signed_current'][j]))
    change = abs(v/w-1.)
    return dict(reference=w, candidate=v, comparable=bool(same), relative=change, limit=.05,
                passed=bool(same and change < .05))
