"""Fixed-step smooth-lid MHD study on a unit square.

Vary only the mode count and time step at Re=10000, Rm=100, B0=(0,0.1).
Measure boundedness, both divergence constraints, stage defects and the SAV
scalar at every step. Keep homogeneous coefficients at matched physical times
for independent resolution and spectral-tail checks. A successful exit only
certifies completion and finite data. Accuracy requires the refinement study.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from math import isclose, isfinite
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any

import numpy as np

from run_support.source import benchmark_provenance, digest
from solver.integrate import Result, integrate
from solver.schemes import default_scheme_name, make_scheme
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd_lid import LegendreMHDLid

ROOT = Path('runs/legendre_mhd_lid')
CPU_SCHEMES = (default_scheme_name(3), 'sdirk3_mrsav', 'sdirk3_7m_mrsav')
METRICS = ('residual', 'scalar_residual', 'divergence_inf', 'continuity_residual')


@dataclass(frozen=True)
class Config:
    n: int
    dt: float
    T: float
    phase: str
    backend: str
    linear_solver: str = 'woodbury'
    re: int = 10_000
    rm: int = 100
    b: float = .1
    gamma: float = 1.
    r0: float = 0.
    scheme: str = 'auto'
    tolerance: float = 1.e-10
    lid: str = '16*x^2*(1-x)^2'
    initial: str = 'steady velocity lift and uniform vertical magnetic field'
    wall: str = 'prescribed normal flux and natural lab Ez=0'
    log_interval: float = 1.
    snapshot_interval: float = 5.
    # Empirical warning limits for this nondimensional experiment only.
    max_scalar: float = .05
    max_energy: float = 1.
    max_speed: float = 3.

    def __post_init__(self) -> None:
        if self.scheme == 'auto':
            name = default_scheme_name(3) if self.backend == 'cpu' else 'sdirk3_mrsav'
            object.__setattr__(self, 'scheme', name)
        if self.scheme not in CPU_SCHEMES or (self.backend == 'cuda' and self.scheme != 'sdirk3_mrsav'):
            raise ValueError('CPU supports the three SDIRK3 SAV pairs. CUDA requires sdirk3_mrsav.')

    def grid(self) -> tuple[list[int], set[int]]:
        if (self.n < 6 or not all(isfinite(v) and v > 0 for v in
                                  (self.T, self.dt, self.log_interval, self.snapshot_interval))
                or self.phase not in ('screen', 'production') or self.backend not in ('cpu', 'cuda')):
            raise ValueError('Invalid case')

        def index(t: float) -> int:
            i = round(t/self.dt)
            if i <= 0 or not isclose(i*self.dt, t, rel_tol=1.e-12):
                raise ValueError(f'Output time {t} must be on the time grid')
            return i

        stop = index(self.T)
        if self.phase == 'screen' and self.T > 2.:
            raise ValueError('Use --phase production for a long run')
        save = {index(t) for t in (.1, .2, .5, 1., 2.) if t < self.T}
        save.update(range(index(self.snapshot_interval), stop, index(self.snapshot_interval)))
        save.add(stop)
        boundaries = save.union(range(index(self.log_interval), stop, index(self.log_interval)))
        return sorted(boundaries), save


def _publish(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix('.tmp')
    if path.suffix == '.json':
        tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    else:
        with tmp.open('wb') as stream:
            np.savez(stream, **data)
    tmp.replace(path)


def _model(cfg: Config) -> Any:
    factory: Any = LegendreMHDLid
    if cfg.backend == 'cuda':
        from solver.spectral.cuda import CudaLegendreMHDLid
        factory = CudaLegendreMHDLid
    return factory(Space(cfg.n), 1/cfg.re, 1/cfg.rm, vertical_field=cfg.b,
                   tolerance=cfg.tolerance, linear_solver=cfg.linear_solver)


def _history(run: Result) -> dict[str, Array]:
    data = {k: np.array([row[k] for row in run.diagnostics]) for k in run.diagnostics[0]}
    data['time'] = np.asarray(run.times)
    for name in METRICS:
        data['stage_'+name] = np.array([0.]+[max(s[name] for s in group) for group in run.stages])
    if not all(np.isfinite(a).all() for a in data.values()):
        raise FloatingPointError('Nonfinite recorded diagnostics')
    return data


def _sample(model: Any, state: Any, cfg: Config) -> tuple[Array, float, float]:
    z = model.vector(state)
    u, v, bx, by, _, _ = model.sample(z)
    speed = float((u*u+v*v).max())**.5
    magnetic = float((bx*bx+by*by).max())**.5
    return (z.get() if cfg.backend == 'cuda' else z), speed, magnetic


def _advance(folder: Path, cfg: Config, model: Any, info: dict[str, Any]) -> None:
    boundaries, save = cfg.grid()
    scheme = make_scheme(cfg.scheme, cfg.gamma)
    z = np.zeros(3*cfg.n**2)
    state = model.state(0., z, cfg.r0)
    frames, times, scalars = [z], [0.], [cfg.r0]
    samples: list[tuple[float, float, float]] = []
    history: dict[str, list[Array]] = {}
    elapsed = 0.
    previous = 0
    for end in boundaries:
        run = integrate(model, scheme, state, [cfg.dt]*(end-previous))
        elapsed += run.seconds
        if run.status != 'complete' or len(run.stages) != end-previous:
            raise RuntimeError(f'At t={run.final.t}: {run.error}')
        state = run.final
        if not isclose(state.t, end*cfg.dt, rel_tol=1.e-11):
            raise RuntimeError('Final time mismatch')
        data = _history(run)
        for key, values in data.items():
            history.setdefault(key, []).append(values[int(previous != 0):])
        vector, speed, magnetic = _sample(model, state, cfg)
        samples.append((state.t, speed, magnetic))
        if end in save:
            frames.append(vector)
            times.append(state.t)
            scalars.append(state.r)
        scalar = float(abs(data['r']).max())
        energy = float(data['total_energy'].max())
        logging.info('step=%d t=%.7g K=%.9g M=%.9g max|r|=%.3g speed=%.5g B=%.5g integration_s=%.2f',
                     end, state.t, data['kinetic_energy'][-1], data['magnetic_energy'][-1],
                     scalar, speed, magnetic, elapsed)
        _publish(folder/'latest.npz', dict(z=vector, time=state.t, r=state.r, step=end))
        info.update(step=end, time=state.t, integration_seconds=elapsed)
        _publish(folder/'manifest.json', info)
        if (scalar > cfg.max_scalar or energy > cfg.max_energy or speed > cfg.max_speed
                or not np.isfinite([speed, magnetic]).all()):
            _publish(folder/'alarm.npz', data)
            raise RuntimeError(f'Empirical safety limit at t={state.t}, inspect the last block')
        previous = end
    _publish(folder/'history.npz', {key: np.concatenate(a) for key, a in history.items()})
    _publish(folder/'snapshots.npz', dict(z=np.stack(frames), time=np.array(times), r=np.array(scalars)))
    _publish(folder/'peaks.npz', dict(zip(('time', 'speed', 'magnetic'), np.array(samples).T, strict=True)))
    if cfg.backend == 'cuda':
        info['factors'] = model.performance_metrics()
    info['files'] = {p.name: digest(p) for p in sorted(folder.glob('*.npz'))}


def compute(folder: Path, cfg: Config) -> None:
    cfg.grid()
    folder.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(folder/'progress.log')])
    start = perf_counter()
    info: dict[str, Any] = dict(format='legendre-mhd-lid-v1', run_id=folder.name, status='running',
                                config=asdict(cfg), job=os.getenv('SLURM_JOB_ID'))
    logging.info('output=%s config=%s', folder, cfg)
    _publish(folder/'manifest.json', info)
    try:
        info['source'] = benchmark_provenance(Path(__file__), cuda=cfg.backend == 'cuda')
        model = _model(cfg)
        try:
            _advance(folder, cfg, model, info)
        finally:
            model.close()
    except Exception as exc:
        logging.exception('Failed after %.2f s', perf_counter()-start)
        info.update(status='failed', error=str(exc), wall_seconds=perf_counter()-start)
        _publish(folder/'manifest.json', info)
        raise
    info.update(status='complete', wall_seconds=perf_counter()-start)
    _publish(folder/'manifest.json', info)
    logging.info('Complete in %.2f s at %s', info['wall_seconds'], folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--dt', type=float, default=.005)
    parser.add_argument('--end', type=float, default=.2)
    parser.add_argument('--phase', choices=('screen', 'production'), default='screen')
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--scheme', choices=('auto', *CPU_SCHEMES), default='auto',
                        help='CPU uses the current third-order default. CUDA requires sdirk3_mrsav.')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Please use a simple run ID')
    if args.backend == 'cuda' and args.scheme not in ('auto', 'sdirk3_mrsav'):
        parser.error('CUDA requires sdirk3_mrsav')
    compute(ROOT/args.run_id, Config(args.n, args.dt, args.end, args.phase, args.backend, scheme=args.scheme))


if __name__ == '__main__':
    main()
