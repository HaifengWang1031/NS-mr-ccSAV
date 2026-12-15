"""Bandaru channel startup and magnetic flux expulsion, arXiv:1505.02313 figs. 4–8.

Vary Q and the space/time discretization, retaining the unit pressure gradient,
one wall-field period, beta=1 and epsilon=.005. Start at rest in the analytic
imposed magnetic field. Compare the centerline field decay and flow growth at
matched times across resolutions and against the independent MAC records.
A finite startup history cannot establish a statistically stationary state.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.polynomial.legendre import legvander

from run_support.records import begin_run, fail_run, finish_run
from run_support.source import PROJECT, provenance
from solver.fourier_legendre import ChannelSpace, FourierLegendreMHD
from solver.fourier_legendre.modes import Modes, apply_rows
from solver.integrate import Result, integrate
from solver.schemes.sdirk3 import SDIRK3

ROOT = PROJECT/'runs/fourier_legendre/flux-v1'
TIMES = (0., 2., 2.1, 2.9, 3., 15.4, 15.5, 16.1, 37., 60.1)
PHYSICS = dict(beta=1., epsilon=.005, drive=1., wall_amplitude=1.)
NX, NZ = 257, 129


@dataclass(frozen=True)
class Config:
    Q: float
    kmax: int
    n: int
    dt: float
    phase: str

    def effective(self) -> dict[str, Any]:
        if (self.phase not in ('screen', 'production') or not isfinite(self.dt)
                or self.dt <= 0 or not isfinite(self.Q) or self.Q <= 0):
            raise ValueError('Invalid phase, step size or Q')
        times = list(TIMES) if self.phase == 'production' else [0., .5]
        if any(not isclose(round(t/self.dt)*self.dt, t, rel_tol=1.e-12) for t in times):
            raise ValueError('All snapshots must lie on the uniform time grid')
        return dict(**asdict(self), **PHYSICS, scheme='sdirk3', kappa=1., T=times[-1],
                    steps=round(times[-1]/self.dt), snapshot_times=times,
                    initial='rest plus analytic harmonic background', output_shape=[NX, NZ],
                    reference='https://arxiv.org/abs/1505.02313')


def _store(path: Path, model: FourierLegendreMHD, result: Result) -> None:
    """Save every accepted node and actual snapshot times, including failed prefixes."""
    if not isinstance(model.modes, Modes):
        raise TypeError('Bandaru snapshots require the channel model with dense modes')
    space = model.space
    x = np.linspace(0., space.length, NX)
    z = -np.cos(np.linspace(0., np.pi, NZ))
    z[NZ//2] = 0.
    X, Z = space.fourier(x), legvander(z, space.n+3)
    background = space.background(x, z, model.wall_amplitude)[0]
    temporary = path.with_suffix('.tmp')
    with h5py.File(temporary, 'x') as data:
        data.attrs.update(status=result.status, scheme='sdirk3', layout='time,x,z',
                          periodic_x_endpoint='duplicated', current='j=-Delta a')
        data['times'] = result.times
        data['grid/x'], data['grid/z'] = x, z
        for key in result.diagnostics[0]:
            data['diagnostics/'+key] = [d[key] for d in result.diagnostics]
        for key in ('residual', 'divergence_inf', 'continuity_residual'):
            rows = [[s[key] for s in step] for step in result.stages]
            data['stages/'+key] = np.asarray(rows, dtype=float).reshape(-1, 4)
        data['final/coefficients'] = model.vector(result.final)
        frames = data.create_group('snapshots')
        frames['time'] = result.snapshot_times
        frames['coefficients'] = np.stack([model.vector(s) for s in result.snapshots])
        for key in ('u', 'w', 'bx', 'bz', 'a', 'omega', 'j'):
            frames.create_dataset(key, (len(result.snapshots), NX, NZ), dtype='f8')
        for i, state in enumerate(result.snapshots):
            fields = model.evaluate(state, x, z)
            for key, field in fields._asdict().items():
                frames[key][i] = field
            magnetic = model.vector(state).reshape(space.shape)[1]
            alpha = apply_rows(magnetic, model.modes.potential[1])
            frames['a'][i] = X@alpha@Z.T+background
    temporary.replace(path)


def run(cfg: Config, root: Path = ROOT) -> Path:
    """Create one new, identified record per resolution, phase and Q."""
    config = cfg.effective()
    space = ChannelSpace(cfg.kmax, cfg.n, config['kappa'])
    source = provenance(task_paths=('tools/__init__.py', 'tools/channel_flux.py'))
    folder, manifest = begin_run(root, config, source, metadata={
        'representation': 'channel-fl-flux-v1', 'log': 'run.log'})
    print(folder, flush=True)
    try:
        with (folder/'run.log').open('x', buffering=1) as log:
            print(config, file=log)

            def progress(index: int, time: float, seconds: float) -> None:
                if index % 500 == 0 or index == config['steps']:
                    print(f'step={index} t={time:.8g} elapsed={seconds:.3f}', file=log)

            model = FourierLegendreMHD(space, Q=cfg.Q, **PHYSICS)
            result = integrate(model, SDIRK3(), model.initial(), np.full(config['steps'], cfg.dt),
                               snapshots=config['snapshot_times'], progress=progress)
            if result.status == 'complete' and (
                    len(result.stages) != config['steps']
                    or not np.allclose(result.snapshot_times, config['snapshot_times'],
                                       rtol=1.e-10, atol=1.e-12)):
                raise RuntimeError('Inconsistent completed time history')
            _store(folder/'results.h5', model, result)
            metrics = dict(steps=len(result.stages), T=result.final.t, seconds=result.seconds,
                           end=result.diagnostics[-1])
            print(result.status, result.error, metrics, file=log)
            finish_run(folder, manifest, status=result.status, error=result.error, metrics=metrics)
    except Exception as exc:
        fail_run(folder, manifest, exc)
        raise
    if result.status != 'complete':
        raise RuntimeError(f'{result.status} at {result.final.t}: {result.error}')
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--Q', type=float, required=True)
    parser.add_argument('--kmax', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--dt', type=float, required=True)
    parser.add_argument('--phase', choices=('screen', 'production'), default='screen')
    run(Config(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()
