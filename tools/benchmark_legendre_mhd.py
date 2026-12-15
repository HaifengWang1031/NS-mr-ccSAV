"""Paired fixed, changing-shift and PI runs of nonperiodic Legendre MHD."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter
from typing import Any

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from run_support.source import benchmark_provenance
from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.integrate import Result, integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD, LegendreMHDState


def initial_state(model: LegendreMHD) -> LegendreMHDState:
    x, y = model.x/model.space.lx, model.y/model.space.ly
    f, g = x*(1-x), y*(1-y)
    fx, gy = (1-2*x)/model.space.lx, (1-2*y)/model.space.ly
    # Independent curls with a nonzero energy exchange.
    z = model.project(40*f**2*(1+x)*g*gy, -20*(2*f*fx*(1+x)+f**2/model.space.lx)*g**2,
                      (f+f**2)*gy*(1+2*g), -fx*(1+2*f)*(g+g**2))
    return model.state(0., z, .01)


def run_case(cpu: LegendreMHD, initial: LegendreMHDState, backend: str, linear: str,
             steps: int, repeats: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    device = backend == 'cuda'
    model: Any
    if device:
        import cupy as cp
        from solver.spectral.cuda import CudaLegendreMHD
        model_type: Any = CudaLegendreMHD
    else:
        model_type = LegendreMHD

    def clock() -> float:
        if device:
            cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    start = clock()
    model = model_type(cpu.space, cpu.nu, cpu.eta, linear_solver=linear)
    state = model.upload_state(initial) if device else initial
    setup = clock()-start
    scheme = SDIRK3MRSAV(gamma=1.)
    paths: dict[str, np.ndarray] = {}
    record: dict[str, Any] = dict(backend=backend, linear_solver=linear, setup_seconds=setup)
    try:
        start = clock()
        scheme.step(model, state, .001)
        record['first_seconds'] = clock()-start
        for kind in ('fixed', 'changing', 'pi'):
            samples = []
            result: Result
            for _ in range(repeats):
                start = clock()
                if kind == 'pi':
                    result = integrate_adaptive(
                        model, scheme, state, None, .001*steps, end_time=.001*steps,
                        controller=PIController(atol=1.e-10, rtol=1.e-6, max_step=.002),
                        scalar_control=ScalarErrorControl(1.e-5, 1.),
                    )
                    tried, accepted = result.attempted_steps, result.accepted_steps
                else:
                    sizes = [.001]*steps if kind == 'fixed' else [.0005, .0015]*(steps//2)
                    result = integrate(model, scheme, state, sizes)
                    tried = accepted = steps
                samples.append(clock()-start)
                if result.status != 'complete':
                    raise RuntimeError(result.error)
            final = model.download_state(result.final) if device else result.final
            paths[kind] = np.append(cpu.vector(final), final.r)
            record[kind] = dict(seconds=samples, ms_per_accepted=1.e3*float(np.median(samples))/accepted,
                                attempted=tried, accepted=accepted, times=result.times,
                                diagnostics=result.diagnostics[-1],
                                max_stage_residual=max(s['residual'] for row in result.stages for s in row))
        if device:
            record['counters'] = model.performance_metrics()
            record['cupy_pool_reserved_bytes'] = cp.get_default_memory_pool().total_bytes()
        else:
            record['counters'] = dict(stokes_factorizations=model.stokes.factorizations,
                                      magnetic_factorizations=model.magnetic.factorizations)
    finally:
        model.close()
    return record, paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--sizes', nargs='+', type=int, default=[32, 64])
    parser.add_argument('--cuda', action='store_true', help='also run both CUDA variants')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.run_id) or min(args.sizes) < 6
            or args.steps < 2 or args.steps % 2 or args.repeats < 1):
        parser.error('Use a simple run ID, size >= 6, positive even step count and repeats >= 1')
    folder = Path('runs/legendre_mhd_benchmark')/args.run_id
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(config=vars(args), nu=.02, eta=.035, lx=1.5, ly=1., gamma=1., r0=.01,
                provenance=benchmark_provenance(Path(__file__), cuda=args.cuda),
                host=platform.node(), job=os.environ.get('SLURM_JOB_ID'))
    (folder/'config.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    for size in args.sizes:
        cpu = LegendreMHD(Space(size, 1.5, 1.), .02, .035, linear_solver='woodbury')
        initial = initial_state(cpu)
        reference: dict[str, np.ndarray] = {}
        for backend in (('cpu', 'cuda') if args.cuda else ('cpu',)):
            for linear in ('direct', 'woodbury'):
                record, finals = run_case(cpu, initial, backend, linear, args.steps, args.repeats)
                if not reference:
                    reference = finals
                for kind, z in finals.items():
                    diff = z[:-1]-reference[kind][:-1]
                    error = float(np.sqrt(cpu.inner(diff, diff)))
                    scalar = float(abs(z[-1]-reference[kind][-1]))
                    record[kind].update(field_l2_difference=error, scalar_difference=scalar)
                    if not np.isfinite([error, scalar]).all() or max(error, scalar) > 1.e-8:
                        raise RuntimeError(f'{kind} disagrees with CPU direct: {error}, {scalar}')
                tag = f'n{size}-{backend}-{linear}'
                np.savez_compressed(folder/f'{tag}.npz', initial=cpu.vector(initial),
                                    fixed=finals['fixed'], changing=finals['changing'], pi=finals['pi'])
                (folder/f'{tag}.json').write_text(json.dumps(record, indent=2, allow_nan=False))
                print(tag, {kind: round(record[kind]['ms_per_accepted'], 4) for kind in finals}, flush=True)
        cpu.close()
    (folder/'complete').touch()


if __name__ == '__main__':
    main()
