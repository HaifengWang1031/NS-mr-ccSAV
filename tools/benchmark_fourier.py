"""Compare full periodic SDIRK3-mr-ccSAV steps at matched nodes across revisions.

Run one case per process. Compare the saved physical fields, all node diagnostics
and stage defects before interpreting the steady-state median integration time.
The warmup includes compilation. Memory figures cover setup through integration,
excluding the export. CuPy pool reservations exclude non-pool CUDA allocations.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import resource
import sys
from time import perf_counter
from typing import Any

import numpy as np

from run_support.source import benchmark_provenance, digest
from solver.core import State
from solver.fourier import FourierMHD, FourierModel, FourierSpace, MHDState
from solver.fourier.forced_mhd import ForcedFourierMHD
from solver.integrate import Result, integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

ROOT = Path('runs/fourier_single')
PHYSICS = {'ns': dict(nu=.01), 'mhd': dict(nu=.01, eta=.02),
           'forced': dict(nu_plus=.001, nu_minus=.002, drag=.01)}
GAMMA = 1.


def _problem(n: int, case: str, gpu: bool) -> tuple[Any, Any]:
    s = FourierSpace(n, n)
    x, y = s.x[0, :], s.y[:, 0, None]
    u = .12+np.sin(y)+.3*np.cos(2*x+3*y)
    v = -.04-np.sin(x)-.2*np.cos(2*x+3*y)
    options: dict[str, Any] = PHYSICS[case].copy()
    if case != 'mhd':
        # Analytic solenoidal load in forward-normalized rFFT coordinates.
        force = np.zeros((2 if case == 'forced' else 1, 2, *s.spectral_shape), complex)
        force[0, 0, 0, 0] = .01
        force[0, 0, 2, 0], force[0, 0, -2, 0] = -.05j, .05j
        force[0, 1, 0, 1] = .015
        if case == 'forced':
            force[1, 0, 1, 0] = force[1, 0, -1, 0] = .01
            force[1, 1, 0, 2] = -.02j
            options['force'] = force
        else:
            options['force'] = force[0] if gpu else lambda t: force[0]
    initial: State = State(0., u, v)
    if case != 'ns':
        b = np.empty((2, n, n))
        b[0] = .1+np.sin(2*y)-.2*np.sin(3*x-y)
        b[1] = -.15+np.sin(x)-.6*np.sin(3*x-y)
        initial = MHDState(0., u, v, magnetic=b)
    if gpu:
        from solver_gpu.fourier import CudaForcedFourierMHD, CudaFourier, CudaFourierMHD
        constructor: Any = dict(ns=CudaFourier, mhd=CudaFourierMHD, forced=CudaForcedFourierMHD)[case]
    else:
        constructor = dict(ns=FourierModel, mhd=FourierMHD, forced=ForcedFourierMHD)[case]
    model = constructor(s, **options)
    return model, model.upload_state(initial) if gpu else initial


def _export(path: Path, model: Any, result: Result, gpu: bool, stride: int) -> None:
    final = model.download_state(result.final) if gpu else result.final
    samples = dict(u=final.u[::stride, ::stride], v=final.v[::stride, ::stride])
    if isinstance(final, MHDState):
        samples['magnetic_field'] = final.magnetic[:, ::stride, ::stride]
    else:
        stage = result.final_stages[-1]
        pressure = model.download_stage_pressure(stage) if gpu else stage.pressure
        samples['pressure'] = pressure[::stride, ::stride]
    history = {key: np.array([node[key] for node in result.diagnostics])
               for key in result.diagnostics[0]}
    for key in ('residual', 'scalar_residual', 'divergence_inf', 'continuity_residual', 'r'):
        history['stage_'+key] = np.array([[stage[key] for stage in row] for row in result.stages])
    if not all(np.isfinite(a).all() for a in (*samples.values(), *history.values())):
        raise ArithmeticError('Nonfinite benchmark output')
    np.savez(path, allow_pickle=False, time=result.times, **samples, **history)


def _measure(args: argparse.Namespace, folder: Path, record: dict[str, Any]) -> None:
    gpu = args.backend == 'gpu'
    record['source'] = benchmark_provenance(Path(__file__), cuda=gpu)
    if gpu:
        import cupy as cp
        pool = cp.get_default_memory_pool()
        record['free_gpu_bytes_at_start'] = cp.cuda.runtime.memGetInfo()[0]
    start = perf_counter()
    model, initial = _problem(args.n, args.case, gpu)
    scheme = SDIRK3MRSAV(gamma=GAMMA)
    if gpu:
        cp.cuda.get_current_stream().synchronize()
    record.update(setup_seconds=perf_counter()-start, space=model.space.metadata())
    samples: list[float] = []
    record['seconds'] = samples
    pool_peak = 0
    for i in range(args.repeat+1):
        count = args.steps if i else 1
        steps = [args.dt]*count
        start = perf_counter()
        run = integrate(model, scheme, initial, steps)
        if gpu:
            cp.cuda.get_current_stream().synchronize()
        elapsed = perf_counter()-start
        if run.status != 'complete' or len(run.stages) != count:
            raise RuntimeError(f'Incomplete at {run.final.t}: {run.error}')
        if not np.isclose(run.final.t, count*args.dt, atol=0., rtol=1.e-11):
            raise RuntimeError('Unexpected final time')
        if gpu:
            pool_peak = max(pool_peak, pool.total_bytes())
        if i:
            samples.append(elapsed)
        else:
            record['cold_seconds'] = elapsed
        print(f'pass {i} steps={count} seconds={elapsed:.6g}', flush=True)
        if i < args.repeat:
            del run  # Do not pin previous outputs while integrating the next sample.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record.update(maxrss_bytes=rss if sys.platform == 'darwin' else 1024*rss,
                  max_cupy_pool_reserved_bytes=pool_peak if gpu else None,
                  median_ms_per_step=float(np.median(samples))*1000/args.steps,
                  end=run.final.t, final=run.diagnostics[-1])
    path = folder/'result.npz'
    stride = (args.n+511)//512
    _export(path, model, run, gpu, stride)
    record.update(sample_stride=stride, sha256=digest(path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    p.add_argument('--case', choices=PHYSICS, required=True)
    p.add_argument('--n', type=int, default=256)
    p.add_argument('--dt', type=float, default=.001)
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()
    if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.run_id) or args.n < 16
            or min(args.steps, args.repeat) < 1 or not np.isfinite(args.dt) or args.dt <= 0):
        p.error('Use a simple run ID, n >= 16 and positive finite controls')
    folder = ROOT/args.run_id
    folder.mkdir(parents=True, exist_ok=False)
    info: dict[str, Any] = dict(format='periodic-fourier-benchmark-v1', status='running',
                                config=vars(args), job=os.getenv('SLURM_JOB_ID'), gamma=GAMMA,
                                physics=PHYSICS[args.case], scheme=SDIRK3MRSAV.name)

    def publish() -> None:
        tmp = folder/'manifest.tmp'
        tmp.write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
        tmp.replace(folder/'manifest.json')

    print(folder, vars(args), flush=True)
    publish()
    try:
        _measure(args, folder, info)
    except Exception as exc:
        info.update(status='failed', error=str(exc))
        publish()
        raise
    info.update(status='complete')
    publish()
    print(f"complete {info['median_ms_per_step']:.5f} ms/step", flush=True)


if __name__ == '__main__':
    main()
