"""Reproduce the secondary-island experiment at fixed physics and selectable resolution.

Use the same physical-time SDIRK3, I control and scalar guard on CPU and CUDA.
Save full modes and flux, stage errors, budgets, attempt times and nearest-node
snapshots. A complete trajectory alone does not establish resolution of a sheet.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
from time import perf_counter
from typing import Any

import h5py
import numpy as np

from run_support.source import benchmark_provenance, digest
from run_support.tearing import basis_digest, load_checkpoint, save_checkpoint
from solver.adaptivity import (
    AdaptiveContinuation, AdaptiveResult, IController, ScalarAmplitudeControl, integrate_adaptive,
)
from solver.fourier_legendre import TearingModel, TearingParameters
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV


RESOLUTIONS = {'S0': (32, 64), 'S1': (64, 96), 'S2': (128, 256), 'S3': (128, 512),
               'S4': (128, 768), 'S5': (192, 768), 'S6': (192, 1024),
               'S7': (256, 1024)}
RTOLS = {'T1': 5.e-5, 'T2': 1.e-5, 'T3': 2.e-6}


def requests(end: float) -> list[float]:
    ticks = [0.]
    for a, b, stride in [(0, 1000, 10), (1000, 1400, 5), (1400, 1750, 2),
                         (1750, 2100, 1), (2100, 2500, 5), (2500, 4000, 10)]:
        ticks.extend(i/10 for i in range(a+stride, b+1, stride) if i/10 < end)
    return [*ticks, end]


@dataclass(frozen=True)
class Case:
    resolution: str
    time_level: str
    backend: str
    end: float
    step: float = .0001
    gamma: float = 1000.
    atol: float = 1.e-8
    r_limit: float = .0001
    checkpoint_span: float = 10.
    checkpoint_seconds: float = 900.
    log_seconds: float = 60.
    max_step: float | None = None
    archive: str = 'raw'
    compact: bool = False

    def control(self) -> IController:
        return IController(atol=self.atol, rtol=RTOLS[self.time_level],
                           min_step=float(np.nextafter(0., 1.)),
                           max_step=float('inf') if self.max_step is None else self.max_step)

    def config(self) -> dict[str, Any]:
        control = asdict(self.control())
        control['max_step'] = self.max_step
        return dict(**asdict(self), physical=asdict(TearingParameters()),
                    modes=RESOLUTIONS[self.resolution], scheme='sdirk3_mrsav', controller=control,
                    scalar='amplitude', requests=requests(self.end), dtype='float64')


def publish(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix('.writing')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def log(folder: Path, message: str) -> None:
    print(message, flush=True)
    with (folder/'progress.log').open('a') as stream:
        print(message, file=stream)


def host_vector(model: Any, state: Any) -> np.ndarray:
    q = model.vector(state)
    return q if isinstance(q, np.ndarray) else q.get()


def write_block(folder: Path, cpu: TearingModel, model: Any, run: AdaptiveResult,
                identity: str, archive: str, previous_o: float | None) -> dict[str, Any]:
    """Archive spectral state plus ordinary Legendre A for basis-independent analysis."""
    assert run.continuation is not None
    target = folder/f'block-{run.continuation.accepted_steps:012d}.h5'
    path = target.with_suffix('.writing')
    with h5py.File(path, 'w') as f:
        f.attrs['identity'] = identity
        f.attrs['job'] = os.getenv('SLURM_JOB_ID', 'local')
        f.attrs['seconds'] = run.seconds
        f.attrs['half_height'] = cpu.parameters.half_height
        f.attrs['units'] = ('physical time, energy, dissipation, flux and measure; '
                            'divide internal divergence and core_magnetic_energy by h^2, '
                            'centerline_velocity and core_normal_rms by h')
        f['time'] = run.times
        for key in run.diagnostics[0]:
            f['nodes/'+key] = [r[key] for r in run.diagnostics]
        for key in ('residual', 'scalar_residual', 'divergence_inf', 'continuity_residual', 'r'):
            f['stages/'+key] = [[stage[key] for stage in step] for step in run.stages]
        for key in ('t', 'step', 'accepted', 'reason', 'error', 'error_u', 'error_r',
                    'previous_accepted_error', 'trial_r', 'factor', 'elapsed_seconds'):
            f['attempts/'+key] = [record[key] for record in run.attempts]
        f['requests'] = run.snapshot_requests
        f['actual'] = run.snapshot_times
        f['r'] = [snap.r for snap in run.snapshots]
        count = len(run.snapshots)
        if archive != 'raw':
            from tools.tearing_frames import archive_frames
            previous_o = archive_frames(f, cpu, model, run, archive, previous_o)
        else:
            k, n = cpu.space.kmax, cpu.space.n
            qs = f.create_dataset('q', (count, cpu.size), dtype='f8')
            flux = f.create_dataset('flux', (count, 2*k+1, n+4), dtype='f8')
            for i, state in enumerate(run.snapshots):
                q = host_vector(model, state)
                qs[i] = q
                flux[i] = cpu.canonical(q)[1]
    path.replace(target)
    return dict(file=target.name, sha256=digest(target), first=run.times[0], last=run.final.t,
                frames=count, previous_o=previous_o, seconds=run.seconds, accepted=run.accepted_steps,
                attempted=run.attempted_steps, job=os.getenv('SLURM_JOB_ID'))


def verify_blocks(folder: Path, blocks: list[dict[str, Any]], time: float,
                  history: AdaptiveContinuation, cursor: int) -> None:
    last, accepted, attempted, frames = 0., 0, 0, 0
    previous_o = None
    for block in blocks:
        accepted += block['accepted']
        attempted += block['attempted']
        frames += block['frames']
        if (block['first'] != last or block['last'] <= last
                or block['file'] != f'block-{accepted:012d}.h5'
                or block['sha256'] != digest(folder/block['file'])):
            raise ValueError('Broken block sequence or checksum')
        with h5py.File(folder/block['file'], 'r') as f:
            if 'measure/secondary_o' in f:
                o = float(f['measure/secondary_o'][-1])
                previous_o = o if np.isfinite(o) else None
        if block['previous_o'] != previous_o:
            raise ValueError('Inconsistent secondary island tracking history')
        last = block['last']
    if (last, accepted, attempted, frames) != (time, history.accepted_steps, history.attempted_steps, cursor):
        raise ValueError('Checkpoint and block history disagree')


def integrate_blocks(case: Case, cpu: TearingModel, model: Any, folder: Path,
                     resume: bool, stop_at: float, setup_seconds: float) -> None:
    identity_data = dict(format='tearing-v1', case=case.config(), basis=basis_digest(cpu),
                         source=benchmark_provenance(Path(__file__), cuda=case.backend == 'cuda'))
    if case.archive != 'raw':
        root = Path(__file__).resolve().parents[1]
        identity_data['frame_sources'] = {name: digest(root/name) for name in
                                          ('tools/tearing_frames.py', 'postprocess/tearing.py')}
    identity = hashlib.sha256(json.dumps(identity_data, sort_keys=True).encode()).hexdigest()
    path, ck = folder/'manifest.json', folder/'checkpoints'
    targets = requests(case.end)
    if resume:
        manifest = json.loads(path.read_text())
        saved = {k: manifest[k] for k in identity_data}
        saved_digest = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
        if (manifest['identity'] != identity or saved_digest != identity
                or manifest['status'] == 'complete'):
            raise ValueError('Completed or incompatible tearing run')
        t, q, r, history, cursor = load_checkpoint(ck, identity, cpu.size)
        if (ck/'pending.json').exists():
            item = json.loads((ck/'pending.json').read_text())
            if item['last'] == t and (not manifest['blocks'] or t > manifest['blocks'][-1]['last']):
                manifest['blocks'].append(item)
        verify_blocks(folder, manifest['blocks'], t, history, cursor)
        if cursor != np.searchsorted(targets, t, side='right'):
            raise ValueError('Snapshot cursor differs from checkpoint time')
        state = model.state(t, q, r)
    else:
        manifest = dict(identity_data, identity=identity, blocks=[], launches=[])
        history, cursor = AdaptiveContinuation(case.step), 0
        state = model.initial()
    manifest['launches'].append(dict(job=os.getenv('SLURM_JOB_ID'), t=state.t, setup=setup_seconds))
    manifest['status'] = 'running'
    publish(path, manifest)
    log(folder, f'{case} id={identity} directory={folder} setup={setup_seconds:.2f}s start={state.t}')
    stop = False

    def interrupt(signum: int, frame: Any) -> None:
        nonlocal stop
        stop = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, interrupt)
    scheme = SDIRK3MRSAV(gamma=case.gamma)
    try:
        while state.t < min(stop_at, case.end) and not stop:
            start = perf_counter()
            last, next_log = state.t, case.log_seconds

            def progress(step: int, time: float, elapsed: float) -> None:
                nonlocal last, next_log
                last = time
                if elapsed >= next_log:
                    log(folder, f'step={history.accepted_steps+step} t={time:.9g}/{case.end:g} '
                                f'block_time={elapsed:.1f}s')
                    next_log += case.log_seconds

            def pause() -> bool:
                return (stop or last >= stop_at or last-state.t >= case.checkpoint_span
                        or perf_counter()-start >= case.checkpoint_seconds)

            run = integrate_adaptive(
                model, scheme, state, None, history.step, end_time=case.end,
                controller=case.control(), scalar_control=ScalarAmplitudeControl(case.r_limit),
                continuation=history, snapshots=targets[cursor:], progress=progress, pause_requested=pause)
            if run.status not in ('paused', 'complete') or run.continuation is None:
                (folder/'failed-attempts.json').write_text(json.dumps(run.attempts[-16:], indent=2))
                raise RuntimeError(f'Failed at t={run.final.t}: {run.error}')
            state, history = run.final, run.continuation
            cursor += len(run.snapshots)
            entries = manifest['blocks']
            previous_o = entries[-1]['previous_o'] if entries else None
            block = write_block(folder, cpu, model, run, identity, case.archive, previous_o)
            publish(ck/'pending.json', block)
            save_checkpoint(ck, identity, state.t, host_vector(model, state), state.r, history, cursor)
            manifest['blocks'].append(block)
            manifest.update(time=state.t, accepted=history.accepted_steps,
                            attempts=history.attempted_steps, frames=cursor)
            publish(path, manifest)
            log(folder, f't={state.t:.10g} accepted={history.accepted_steps} '
                        f'rejected={history.attempted_steps-history.accepted_steps} '
                        f'frames={cursor} integration={run.seconds:.2f}s io+integration={perf_counter()-start:.2f}s')
            del run
        if state.t == case.end:
            if cursor != len(targets):
                raise ValueError('Missing snapshot requests')
            verify_blocks(folder, manifest['blocks'], state.t, history, cursor)
            manifest['status'] = 'complete'
        else:
            manifest['status'] = 'paused'
        manifest.update(time=state.t, accepted=history.accepted_steps,
                        attempts=history.attempted_steps, frames=cursor)
        publish(path, manifest)
        log(folder, f"{manifest['status']} t={state.t} manifest={path}")
    except Exception as exc:
        manifest.update(status='failed', failure=str(exc))
        publish(path, manifest)
        log(folder, f'failed {exc}')
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--resolution', choices=RESOLUTIONS, default='S0')
    parser.add_argument('--time-level', choices=RTOLS, default='T1')
    parser.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--end', type=float, default=1.)
    parser.add_argument('--pause-at', type=float)
    parser.add_argument('--max-step', type=float, help='Physical step cap, defaults to 1.6/K in production')
    parser.add_argument('--archive', choices=['raw', 'validation', 'full'], default='raw')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--production', action='store_true')
    parser.add_argument('--compact', action='store_true', help='Share parity blocks and wall tables (even n >= 128)')
    args = parser.parse_args()
    if not 0. < args.end <= 400 or (args.pause_at is not None and not 0 < args.pause_at < args.end):
        parser.error('Invalid absolute end or pause time')
    if not args.production and (args.end > 10 or args.resolution not in ('S0', 'S1')):
        parser.error('Large runs require --production')
    if args.production:
        cap = 1.6 / RESOLUTIONS[args.resolution][0]
        if args.max_step is None:
            args.max_step = cap
        if args.max_step > cap:
            parser.error('Production requires a step cap at most 1.6/K')
    if args.max_step is not None and (not np.isfinite(args.max_step) or args.max_step < Case.step):
        parser.error('The maximum step must be finite and at least the starting step')
    case = Case(args.resolution, args.time_level, args.backend, args.end, max_step=args.max_step,
                archive=args.archive, compact=args.compact)
    folder = args.directory
    if not args.resume:
        folder.mkdir(parents=True, exist_ok=False)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (folder/'checkpoints').mkdir(exist_ok=True)
        start = perf_counter()
        p = TearingParameters()
        cpu = TearingModel(p.space(*RESOLUTIONS[case.resolution]), p, compact=case.compact)
        model: Any = cpu
        if case.backend == 'cuda':
            from solver_gpu.fourier_legendre import CudaFourierLegendreMHD
            model = CudaFourierLegendreMHD(cpu)
        try:
            integrate_blocks(case, cpu, model, folder, args.resume,
                             args.pause_at or case.end, perf_counter()-start)
        finally:
            if model is not cpu:
                model.close()


if __name__ == '__main__':
    main()
