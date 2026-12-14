"""Bandaru hysteresis check in one pressure-driven periodic channel.

Hold kappa, beta, epsilon, wall field and drive fixed. Sweep Q in both directions
in separate runs starting from rest. Continue physical U,B from the preceding Q.
Compare consecutive time-window means of centerline velocity and magnetic energy.
Direction-dependent finite-window separation alone does not establish bistability.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np

from run_support.source import digest, provenance
from solver.fourier_legendre import ChannelSpace, ChannelState, FourierLegendreMHD
from solver.integrate import integrate
from solver.schemes.sdirk3 import SDIRK3

ROOT = Path('runs/fourier_legendre/branch-v1')
PHYSICS = dict(epsilon=.005, beta=1., wall_amplitude=1., drive=1.)
OBSERVABLES = ('centerline_velocity', 'core_magnetic_energy')
FLOORS = np.array([1., .01])


@dataclass(frozen=True)
class Sweep:
    kmax: int
    n: int
    dt: float
    points: tuple[float, ...]
    phase: str
    window: float = 20.
    min_windows: int = 3
    max_windows: int = 18
    tolerance: float = .005

    def steps(self) -> int:
        if (not np.isfinite([self.dt, self.window, self.tolerance, *self.points]).all()
                or min(self.dt, self.window, self.tolerance, *self.points) <= 0
                or self.phase not in ('screen', 'production') or not self.points
                or not (2 <= self.min_windows <= self.max_windows)):
            raise ValueError('Invalid sweep')
        if self.phase == 'production' and (len(self.points) < 2 or self.max_windows < 3):
            raise ValueError('Expected a full sweep')
        delta = np.diff(self.points)
        if not ((delta > 0).all() or (delta < 0).all()):
            raise ValueError('Expected strictly increasing or decreasing Q')
        count = round(self.window/self.dt)
        if count < 1 or not np.isclose(count*self.dt, self.window, rtol=1.e-12, atol=0.):
            raise ValueError('Use an integral number of steps per window')
        return count


def _publish(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def _point(folder: Path, cfg: Sweep, index: int, previous: ChannelState | None,
           info: dict[str, Any]) -> ChannelState:
    q = cfg.points[index]
    m = FourierLegendreMHD(ChannelSpace(cfg.kmax, cfg.n), Q=q, **PHYSICS)
    state = m.initial() if previous is None else m.transfer(previous)
    scheme = SDIRK3()
    steps = [cfg.dt]*cfg.steps()
    row: dict[str, Any] = dict(Q=q, windows=[], qualified=False)
    info['points'].append(row)
    old = None
    for block in range(cfg.max_windows):
        run = integrate(m, scheme, state, steps)
        data = {key: np.array([d[key] for d in run.diagnostics]) for key in run.diagnostics[0]}
        path = folder/f'point-{index:02d}-window-{block:02d}.npz'
        residual = np.array([max(s['residual'] for s in ss) for ss in run.stages])
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez(stream, history=np.array([data[k] for k in info['keys']]),
                     time=run.times, residual=residual, initial=m.vector(state), final=m.vector(run.final))
        path.with_suffix('.tmp').replace(path)
        entry: dict[str, Any] = dict(file=path.name, sha256=digest(path), seconds=run.seconds,
                                     time=run.final.t, steps=len(run.stages), status=run.status)
        row['windows'].append(entry)
        if run.status != 'complete' or len(run.stages) != len(steps):
            raise RuntimeError(f'Q={q} t={run.final.t} {run.error}')
        means = np.array([np.trapezoid(data[key], x=run.times)/cfg.window for key in OBSERVABLES])
        entry['means'] = means.tolist()
        if old is not None:
            drift = abs(means-old)/np.maximum(np.maximum(abs(means), abs(old)), FLOORS)
            entry['drift'] = drift.tolist()
            row['qualified'] = block+1 >= cfg.min_windows and bool(np.all(drift <= cfg.tolerance))
        state, old = run.final, means
        _publish(folder/'manifest.json', info)
        logging.info('Q=%g t=%g Uc=%.7g Bcore=%.7g drift=%s qualified=%s seconds=%.3f',
                     q, state.t, *means, entry.get('drift'), row['qualified'], run.seconds)
        if row['qualified']:
            break
    return state


def compute(run_id: str, cfg: Sweep) -> Path:
    cfg.steps()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('Invalid run ID')
    space = ChannelSpace(cfg.kmax, cfg.n)
    folder = ROOT/run_id
    folder.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(folder/'progress.log')])
    model = FourierLegendreMHD(space, Q=cfg.points[0], **PHYSICS)
    info: dict[str, Any] = dict(format='fl-branch-v1', id=run_id, status='running', config=asdict(cfg),
                                physics=PHYSICS, kappa=space.kappa, scheme='sdirk3', points=[],
                                observables=OBSERVABLES, floors=FLOORS.tolist(),
                                keys=list(model.diagnostics(model.initial())))
    logging.info('output=%s %s', folder, cfg)
    _publish(folder/'manifest.json', info)
    try:
        info['source'] = provenance(task_paths=('tools/channel_branch.py',))
        previous = None
        for i in range(len(cfg.points)):
            previous = _point(folder, cfg, i, previous, info)
    except Exception as exc:
        info.update(status='failed', error=str(exc))
        _publish(folder/'manifest.json', info)
        logging.exception('Failed')
        raise
    info.update(status='complete')
    _publish(folder/'manifest.json', info)
    logging.info('Complete %s', folder)
    return folder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--phase', choices=('screen', 'production'), default='screen')
    p.add_argument('--points', type=float, nargs='+', required=True)
    p.add_argument('--kmax', type=int, default=12)
    p.add_argument('--n', type=int, default=24)
    p.add_argument('--dt', type=float, default=.005)
    args = p.parse_args()
    options = dict(kmax=args.kmax, n=args.n, dt=args.dt, points=tuple(args.points), phase=args.phase)
    cfg = Sweep(**options, window=.5, min_windows=2, max_windows=2) if args.phase == 'screen' else Sweep(**options)
    compute(args.run_id, cfg)


if __name__ == '__main__':
    main()
