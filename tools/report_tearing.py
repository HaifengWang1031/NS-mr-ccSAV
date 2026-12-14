"""Check explicit Fourier–Legendre archives without launching time integration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from postprocess.tearing_events import compare, events
from postprocess.tearing_history import History, read_run
from run_support.source import digest


def _inspect(folder: Path, until: float | None) -> tuple[dict[str, Any], History]:
    summary, history = read_run(folder, until)
    summary['events'] = events(history, 2*np.pi/summary['physical']['k'])
    summary['manifest_sha256'] = digest(folder/'manifest.json')
    return summary, history


def screening(summary: dict[str, Any]) -> list[str]:
    """Gate a t=220 event screen, independently of spatial convergence."""
    events_ = summary['events']
    failures = []
    if summary['compared_until'] < 220. or summary['frames'] < 726:
        failures.append('incomplete event window')
    if summary['cap'] is None or summary['cap'] > 1.6/summary['modes'][0]:
        failures.append('step cap')
    if not (summary['backend'] == 'cuda' and summary['scheme'] == 'sdirk3_mrsav'
            and summary['gamma'] == 1000 and summary['scalar_limit'] == 1.e-4):
        failures.append('unexpected scheme or backend')
    if events_['secondary_frames'] < 3:
        failures.append('no sustained closed secondary loop')
    for key in ('kinetic_energy_integral', 'secondary_depth', 'secondary_width'):
        if not events_[key] or events_[key]['value'] <= 0:
            failures.append(key)
    if not events_['kinetic_energy_integral'] or not events_['kinetic_energy_integral']['interior']:
        failures.append('kinetic peak not bracketed')
    if summary['time'] == 400 and (summary['frames'], summary['stored']) != (936, 936):
        failures.append('missing final fields')
    return failures


def refinement_axis(old: dict[str, Any], new: dict[str, Any]) -> str:
    """Require a genuinely finer space or a distinct, tighter time grid."""
    if old['id'] == new['id']:
        raise ValueError('Cannot compare a run to itself for refinement')
    k, n = old['modes']
    new_k, new_n = new['modes']
    if old['modes'] == new['modes']:
        if (new['rtol'] > old['rtol'] or new['cap'] > old['cap']
                or (new['rtol'], new['cap']) == (old['rtol'], old['cap'])):
            raise ValueError('Expected tighter time controls')
        return 'time'
    if old['rtol'] == new['rtol']:
        if k == new_k and new_n > n and old['cap'] == new['cap']:
            return 'wall'
        if n == new_n and new_k > k and new['cap'] <= old['cap']:
            return 'periodic'
    raise ValueError('Expected refinement along a single spatial axis at the same time level')


def report(folder: Path, output: Path, *, until: float | None = None,
           previous: Path | None = None, gate: str = 'integrity') -> dict[str, Any]:
    """Write the measured history even when a refinement test fails."""
    summary, history = _inspect(folder, until)
    failures = screening(summary) if gate != 'integrity' else []
    if previous is not None:
        baseline, old = _inspect(previous, until)
        for key in ('physical', 'scheme', 'gamma', 'scalar_limit', 'source', 'frame_sources', 'backend'):
            if summary[key] != baseline[key]:
                raise ValueError(f'Incompatible reference: {key}')
        if not np.array_equal(history['requested'], old['requested']):
            raise ValueError('Inconsistent comparison requests')
        delta = compare(baseline['events'], summary['events'], old, history, 2*np.pi/summary['physical']['k'])
        summary['comparison'] = dict(previous=baseline['id'], **delta)
        if gate == 'refinement':
            failures.extend('previous: '+issue for issue in screening(baseline))
            if not failures:
                axis = refinement_axis(baseline, summary)
                summary['comparison']['axis'] = axis
                if axis == 'time' and summary['node_sha256'] == baseline['node_sha256']:
                    failures.append('unchanged time grid')
            if not delta['passed']:
                failures.append('refinement')
    elif gate == 'refinement':
        raise ValueError('Specify the previous trajectory for a refinement gate')
    summary.update(gate=gate, failures=failures, passed=not failures)
    if output.resolve().is_relative_to(folder.resolve()) or (
            previous is not None and output.resolve().is_relative_to(previous.resolve())):
        raise ValueError('Report directory must be outside the run')
    output.mkdir(parents=True, exist_ok=False)
    csv = output/'history.csv'
    np.savetxt(csv, np.column_stack(list(history.values())), delimiter=',',
               header=','.join(history), comments='')
    summary['history_sha256'] = digest(csv)
    root = Path(__file__).resolve().parents[1]
    summary['analysis'] = {k: digest(root/k) for k in (
        'postprocess/tearing_history.py', 'postprocess/tearing_events.py', 'tools/report_tearing.py')}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--until', type=float)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--gate', choices=('integrity', 'screen', 'refinement'), default='integrity')
    args = parser.parse_args()
    summary = report(args.run, args.output, until=args.until, previous=args.previous, gate=args.gate)
    print(json.dumps(summary, allow_nan=False))
    if not summary['passed']:
        raise SystemExit('Failed: '+', '.join(summary['failures']))


if __name__ == '__main__':
    main()
