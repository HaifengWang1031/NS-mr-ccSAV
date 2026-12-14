"""Bandaru channel MHD on CPU and CUDA.

At identical Q, epsilon, beta, gamma and initial data, compare complete
SDIRK3-mr-ccSAV steps including stage checks and diagnostics. Save cold and
warm times and validate final joint-energy errors against a CPU trajectory.
A short benchmark measures backend overhead, not a steady state.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any

import numpy as np

from run_support.source import benchmark_provenance, digest
from solver.fourier_legendre import ChannelSpace, FourierLegendreMHD
from solver.core import Scheme
from solver.integrate import integrate
from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

ROOT = Path('runs/fourier_legendre')
PHYSICS = dict(epsilon=.005, beta=1., drive=1., wall_amplitude=1.)
GAMMA = 1000.


def _publish(path: Path, data: Any) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def _model(cpu: FourierLegendreMHD, backend: str) -> Any:
    if backend == 'cpu':
        return cpu
    from solver_gpu.fourier_legendre import CudaFourierLegendreMHD
    return CudaFourierLegendreMHD(cpu, graph=backend == 'graph')


def _validate(run: Any) -> None:
    if run.status != 'complete':
        raise RuntimeError(f'Failed at t={run.final.t}, {run.error}')


def _save_run(path: Path, model: Any, run: Any, backend: str) -> dict[str, Any]:
    q = model.vector(run.final)
    if backend != 'cpu':
        q = q.get()
    history: dict[str, Any] = {name: np.array([d[name] for d in run.diagnostics]) for name in run.diagnostics[0]}
    for key in ('divergence_inf', 'residual', 'scalar_residual', 'continuity_residual'):
        history['stage_'+key] = np.array([[s[key] for s in stages] for stages in run.stages])
    if hasattr(run, 'attempts'):
        for key in run.attempts[0]:
            history['attempt_'+key] = np.array([a[key] for a in run.attempts])
    np.savez(path, **history, time=run.times, final=q)
    _validate(run)
    return dict(backend=backend, end=run.final.t, steps=len(run.times)-1,
                max_abs_r=float(abs(history['r']).max()),
                max_stage_divergence=float(history['stage_divergence_inf'].max()),
                max_stage_residual=float(history['stage_residual'].max()),
                seconds=run.seconds, file=path.name, final=run.diagnostics[-1])


def benchmark(out: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    scheme = SDIRK3MRSAV(gamma=GAMMA)
    results = []
    for k, n in args.sizes:
        start = perf_counter()
        cpu = FourierLegendreMHD(ChannelSpace(k, n), Q=args.q, **PHYSICS)
        basis_seconds = perf_counter()-start
        for backend in args.backends:
            start = perf_counter()
            model = _model(cpu, backend)
            try:
                initial = model.initial()
                setup = perf_counter()-start
                cold = integrate(model, scheme, initial, [args.dt])
                _validate(cold)
                times = []
                for _ in range(args.repeat):
                    run = integrate(model, scheme, initial, [args.dt]*args.steps)
                    _validate(run)
                    times.append(run.seconds)
                path = out/f'{k}-{n}-{backend}.npz'
                row = _save_run(path, model, run, backend)
                row.update(kmax=k, n=n, basis_seconds=basis_seconds, setup_seconds=setup,
                           cold_seconds=cold.seconds, repeats=times,
                           ms=1000*float(np.median(times))/args.steps)
                if backend == 'cpu':
                    ref = run.final
                else:
                    host = model.download_state(run.final)
                    row['joint_difference'] = float(np.linalg.norm(cpu.vector(host)-cpu.vector(ref)))
                    row['scalar_difference'] = abs(host.r-ref.r)
                    if max(row['joint_difference'], row['scalar_difference']) > 1.e-9:
                        raise ArithmeticError(
                            f"CUDA mismatch for {path}: joint={row['joint_difference']:.8g}, "
                            f"scalar={row['scalar_difference']:.8g}")
                logging.info('K=%d n=%d %s %.4f ms/step', k, n, backend, row['ms'])
                results.append(row)
            finally:
                if backend != 'cpu':
                    model.close()
    return results


def adaptive(out: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Match T and spatial modes. Count retries, compare with dt/8 on the CPU."""
    rows = []
    scheme = SDIRK3MRSAV(gamma=GAMMA)
    reference_scheme: Scheme[FourierLegendreMHD] = scheme
    run: Any
    end = args.steps*args.dt
    for k, n in args.sizes:
        cpu = FourierLegendreMHD(ChannelSpace(k, n), Q=args.q, **PHYSICS)
        ref = integrate(cpu, reference_scheme, cpu.initial(), [args.dt/8]*(8*args.steps))
        row = _save_run(out/f'{k}-{n}-reference.npz', cpu, ref, 'cpu')
        rows.append(dict(row, kmax=k, n=n, policy='reference'))
        for backend in args.backends:
            model = _model(cpu, backend)
            try:
                initial = model.initial()
                _validate(integrate(model, scheme, initial, [args.dt]))
                for policy in ('fixed', 'alternating', 'pi'):
                    samples = []
                    for _ in range(args.repeat):
                        if policy == 'pi':
                            run = integrate_adaptive(
                                model, scheme, initial, end, args.max_step,
                                controller=PIController(atol=args.rtol*.01, rtol=args.rtol,
                                                        max_step=args.max_step),
                                scalar_control=ScalarErrorControl(atol=args.scalar_atol, gamma=GAMMA))
                        else:
                            steps = (np.tile([.5, 1.5], args.steps//2) if policy == 'alternating'
                                     else np.ones(args.steps))
                            run = integrate(model, scheme, initial, steps*args.dt)
                        _validate(run)
                        samples.append(run.seconds)
                    path = out/f'{k}-{n}-{backend}-{policy}.npz'
                    row = _save_run(path, model, run, backend)
                    host = run.final if backend == 'cpu' else model.download_state(run.final)
                    if not np.isclose(host.t, end, atol=1.e-12, rtol=1.e-12):
                        raise RuntimeError('Unmatched endpoint')
                    attempts = len(run.attempts) if policy == 'pi' else row['steps']
                    row.update(kmax=k, n=n, policy=policy, repeats=samples, attempts=attempts,
                               rejected=attempts-row['steps'], median=float(np.median(samples)),
                               joint_difference=float(np.linalg.norm(cpu.vector(host)-cpu.vector(ref.final))),
                               scalar_difference=abs(host.r-ref.final.r))
                    logging.info('K=%d n=%d %s %s %d/%d accepted, %.4fs, difference %.4e',
                                 k, n, backend, policy, row['steps'], attempts,
                                 row['median'], row['joint_difference'])
                    rows.append(row)
            finally:
                if backend != 'cpu':
                    model.close()
    return rows


def replay(out: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Isolate local backend differences by starting each window at the same CPU state."""
    scheme = SDIRK3MRSAV(gamma=GAMMA)
    results = []
    for k, n in args.sizes:
        cpu = FourierLegendreMHD(ChannelSpace(k, n), Q=args.q, **PHYSICS)
        for backend in args.backends[1:]:
            gpu = _model(cpu, backend)
            state = cpu.initial()
            windows = []
            try:
                for i in range(0, args.steps, args.window_steps):
                    steps = [args.dt]*min(args.window_steps, args.steps-i)
                    host = integrate(cpu, scheme, state, steps)
                    device = integrate(gpu, scheme, gpu.upload_state(state), steps)
                    _validate(host)
                    _validate(device)
                    y = gpu.download_state(device.final)
                    diff = float(np.linalg.norm(cpu.vector(y)-cpu.vector(host.final)))
                    scalar = abs(y.r-host.final.r)
                    windows.append((state.t, y.t, diff, scalar))
                    state = host.final
            finally:
                gpu.close()
            path = out/f'{k}-{n}-{backend}-windows.npz'
            start, end, joint_error, scalar_error = np.asarray(windows).T
            np.savez(path, start=start, end=end, joint_error=joint_error, scalar_error=scalar_error)
            maximum = max(joint_error.max(), scalar_error.max())
            logging.info('K=%d n=%d %s %d windows, maximum difference %.4e', k, n, backend,
                         len(windows), maximum)
            if not np.isfinite(maximum) or maximum > 1.e-9:
                raise ArithmeticError(f'Window mismatch for {path}: {maximum:.8g}')
            results.append(dict(kmax=k, n=n, backend=backend, windows=len(windows), file=path.name,
                                max_joint=float(joint_error.max()), max_scalar=float(scalar_error.max())))
    return results


def _size(text: str) -> tuple[int, int]:
    k, n = map(int, text.split('x'))
    ChannelSpace(k, n)
    return k, n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    studies = {'benchmark': benchmark, 'adaptive': adaptive, 'replay': replay}
    parser.add_argument('--case', choices=studies, default='benchmark')
    parser.add_argument('--window-steps', type=int, default=200, help='CPU reset interval for replay only')
    parser.add_argument('--sizes', type=_size, nargs='+', default=[(12, 20), (32, 48), (64, 96)])
    parser.add_argument('--backends', nargs='+', default=['cpu'], choices=('cpu', 'eager', 'graph'))
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--dt', type=float, default=.002)
    parser.add_argument('--q', type=float, default=.5)
    parser.add_argument('--max-step', type=float, default=.02)
    parser.add_argument('--rtol', type=float, default=1.e-5)
    parser.add_argument('--scalar-atol', type=float, default=1.e-6)
    args = parser.parse_args()
    if args.case == 'replay' and (len(args.backends) < 2 or args.window_steps < 1 or args.repeat != 1):
        parser.error('Replay requires CPU plus CUDA, positive window steps and --repeat 1')
    controls = [args.q, args.dt, args.max_step, args.rtol, args.scalar_atol]
    if args.case == 'adaptive' and args.steps%2:
        parser.error('Alternating steps require an even number of steps')
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id)
            or len(set(args.backends)) != len(args.backends) or args.backends[0] != 'cpu'
            or len(set(args.sizes)) != len(args.sizes) or min(args.steps, args.repeat) < 1
            or not np.isfinite(controls).all() or min(controls) <= 0):
        parser.error('Require a simple run ID, distinct cases, CPU reference first and positive controls')
    out = ROOT/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out/'run.log')])
    manifest = out/'manifest.json'
    info: dict[str, Any] = dict(format='fourier-legendre-v1', status='running', config=vars(args),
                                physics=PHYSICS, gamma=GAMMA, job=os.getenv('SLURM_JOB_ID'))
    logging.info('output=%s config=%s', out, info)
    _publish(manifest, info)
    try:
        info['source'] = benchmark_provenance(Path(__file__), cuda=len(args.backends)>1)
        _publish(manifest, info)
        study = studies[args.case]
        info['results'] = study(out, args)
        info['files'] = {p.name: digest(p) for p in sorted(out.glob('*.npz'))}
    except Exception as exc:
        info.update(status='failed', error=str(exc))
        _publish(manifest, info)
        logging.exception('Run failed')
        raise
    info.update(status='complete')
    _publish(manifest, info)
    logging.info('Complete %s', out)


if __name__ == '__main__':
    main()
