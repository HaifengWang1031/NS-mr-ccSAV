"""Compare CPU and CUDA SDIRK3-mr-ccSAV on a forced no-slip unit square.

Run with python -m tools.benchmark_cuda_fem --run-id NAME --size 32.
Each repeat starts at rest. Only the step loop, scalar stage records and
final device synchronization are timed as advancement. The pressure fields
are stage increment multipliers.
"""

import argparse
import json
import math
import os
import platform
import re
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from run_support.source import benchmark_provenance
from solver.core import Trial
from solver.fem import FEMModel, Space
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

# CPU weak-load regression tolerances plus relative mass norm and pressure gauge.
LIMITS = dict(velocity_inf=2e-10, velocity_mass_rel=1e-8, r_abs=2e-11,
              pressure_inf=2e-8, pressure_integral_abs=1e-9,
              diagnostic_scaled=2e-10, all_pressure_rows=1e-9)


def _environment(source: dict[str, Any]) -> dict[str, Any]:
    """Preserve the flat FEM environment fields used by earlier readers."""
    cuda = source['cuda']
    return dict(platform=source['platform'], python=platform.python_version(),
                packages={**source['packages'], **cuda['packages']},
                cupy=cuda['cupy'], driver=cuda['driver'], runtime=cuda['runtime'],
                gpu=cuda['gpu'], cpu_thread_limit=1, mps_percentage=cuda['mps'],
                job_id=os.getenv('SLURM_JOB_ID'))


def _memory(cp: Any) -> dict[str, int]:
    """Post-phase snapshots, not peaks. Free device memory also reflects other processes."""
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    return dict(pool_used_bytes=pool.used_bytes(), pool_reserved_bytes=pool.total_bytes(),
                device_free_bytes=free, device_total_bytes=total)


def _advance(scheme: SDIRK3MRSAV, model: Any, state: Any, steps: list[float],
             device: Any = None) -> tuple[Trial, dict[str, Any]]:
    checks: list[tuple[float, float, float, float]] = []
    if device is not None:
        device.synchronize()
    start = perf_counter()
    for dt in steps:
        trial = scheme.step(model, state, dt)
        state = trial.state
        checks.extend((s.residual, s.scalar_residual, s.continuity_residual, s.divergence_inf)
                      for s in trial.stages)
    if device is not None:
        device.synchronize()
    elapsed = perf_counter() - start
    residual, scalar, weak, divergence = np.max(np.abs(checks), axis=0)
    return trial, dict(seconds=elapsed, seconds_per_step=elapsed / len(steps), max_residual=residual,
                       max_scalar_residual=scalar, max_continuity_residual=weak, max_divergence_inf=divergence)


def _compare(cpu: FEMModel, gpu: Any, reference: Trial, result: Trial, diagnostics: dict[str, float]) -> dict[str, Any]:
    state = gpu.download_state(result.state)
    if state.t != reference.state.t:
        raise ValueError('Inconsistent final times')
    velocity = cpu.vector(reference.state)
    delta = cpu.vector(state) - velocity
    error = math.sqrt(cpu.inner(delta, delta))
    rechecked = cpu.diagnostics(state)
    # A weakly solenoidal P2 field can have nonzero pointwise divergence.
    # Compare physical values separately from the P1 constraint.
    diagnostic_error = max(abs(diagnostics[key]-value)/(1+abs(value)) for key, value in rechecked.items())
    pressures = []
    for a, b in zip(reference.stages, result.stages, strict=True):
        p = gpu.download_stage_pressure(b)
        pressures.append(dict(error_inf=cpu.max_abs(p - a.pressure), cpu_inf=cpu.max_abs(a.pressure),
                              cpu_integral=cpu.pressure_integral(a.pressure), gpu_integral=cpu.pressure_integral(p)))
    return dict(t=state.t, velocity_inf=cpu.max_abs(delta), velocity_mass_abs=error,
                velocity_mass_rel=error / math.sqrt(cpu.inner(velocity, velocity)),
                r_abs=abs(state.r - reference.state.r), last_step_pressures=pressures,
                pressure_inf=max(p['error_inf'] for p in pressures),
                pressure_integral_abs=max(abs(p[k]) for p in pressures for k in ('cpu_integral', 'gpu_integral')),
                gpu_final_rechecked_on_cpu=rechecked, diagnostic_scaled=diagnostic_error,
                all_pressure_rows=rechecked['continuity_residual'])


def _new_record(args: argparse.Namespace, scheme: SDIRK3MRSAV, steps: list[float],
                warm_dt: float, cp: Any) -> dict[str, Any]:
    source = benchmark_provenance(Path(__file__), cuda=True)
    return dict(schema=1, config=vars(args), source_sha256=source['code_sha256'], provenance=source,
                scheme=scheme.name,
                environment=_environment(source), step_sizes=steps, warmup_dt=warm_dt,
                problem='unit square, no slip, u0=0, force=(16*x*(1-x)*y*(1-y),0)',
                cpu_backend='weak loads, direct SuperLU, single cached shift',
                gpu_backend='weak loads, cuDSS, single cached shift, precomputed constant force load',
                pressure='last step stage increment multipliers, coefficient infinity norm and integral',
                continuity='weak P1 residual, divergence_inf is the physical maximum at quadrature points',
                memory_sampling='phase snapshots only, CuPy pool excludes external allocations, device free is shared',
                memory_before_setup=_memory(cp))


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import cupy as cp
    from solver.fem.cuda import CudaFEM

    device = cp.cuda.Device(args.device)
    device.use()
    scheme = SDIRK3MRSAV(args.gamma)
    steps = [args.dt] * args.steps
    if args.variable:
        steps = [args.dt * (0.8 + 0.4 * i / (args.steps - 1)) for i in range(args.steps)]
    warm_dt = 0.7 * args.dt if args.variable else args.dt
    record = _new_record(args, scheme, steps, warm_dt, cp)
    space = Space(args.size, args.size)
    start = perf_counter()
    cpu = FEMModel(space, args.nu, fem_load_mode='weak', cache_size=1)
    cpu_seconds = perf_counter() - start
    start = perf_counter()
    force = cpu.project(lambda x, y: (16 * x * (1 - x) * y * (1 - y), 0.))
    cpu.force = lambda t: force
    initial = cpu.state(0., cpu.zero_velocity(), args.initial_r)
    input_seconds = perf_counter() - start
    device.synchronize()
    start = perf_counter()
    with closing(CudaFEM(space, args.nu, force=force, device=args.device)) as gpu:
        device.synchronize()
        gpu_seconds = perf_counter() - start
        start = perf_counter()
        uploaded = gpu.upload_state(initial)
        device.synchronize()
        record['setup'] = dict(free_velocity_dofs=len(force), pressure_dofs=int(cpu.pressure_basis.N),
                               cpu_model_seconds=cpu_seconds, shared_input_seconds=input_seconds,
                               gpu_model_seconds=gpu_seconds, state_upload_seconds=perf_counter() - start,
                               memory=_memory(cp))
        record['warmup'] = dict(cpu=_advance(scheme, cpu, initial, [warm_dt])[1],
                                gpu=_advance(scheme, gpu, uploaded, [warm_dt], device)[1], memory=_memory(cp))
        repeats = []
        for _ in range(args.repeats):
            reference, cpu_stats = _advance(scheme, cpu, initial, steps)
            result, gpu_stats = _advance(scheme, gpu, uploaded, steps, device)
            memory = _memory(cp)
            cpu_stats['final'] = cpu.diagnostics(reference.state)
            gpu_stats['final'] = gpu.diagnostics(result.state)
            repeats.append(dict(cpu=cpu_stats, gpu=gpu_stats, memory=memory,
                                comparison=_compare(cpu, gpu, reference, result, gpu_stats['final'])))
            del reference, result
        record['gpu_cumulative_metrics'] = gpu.performance_metrics()
    cpu_step = median(r['cpu']['seconds_per_step'] for r in repeats)
    gpu_step = median(r['gpu']['seconds_per_step'] for r in repeats)
    errors = {name: max(r['comparison'][name] for r in repeats) for name in LIMITS}
    record.update(repeats=repeats, median_cpu_step_seconds=cpu_step, median_gpu_step_seconds=gpu_step,
                  speedup=cpu_step / gpu_step, cpu_cumulative_metrics=cpu.performance_metrics(),
                  max_errors=errors, limits=LIMITS, passed=all(errors[k] <= limit for k, limit in LIMITS.items()))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--size', type=int, required=True)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--dt', type=float, default=.01)
    parser.add_argument('--nu', type=float, default=.01)
    parser.add_argument('--gamma', type=float, default=1.)
    parser.add_argument('--initial-r', type=float, default=.2, help='nonzero to exercise the SAV response')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--variable', action='store_true', help='prescribed linear ramp from 0.8 dt to 1.2 dt')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.run_id):
        parser.error('invalid run ID')
    if args.size < 2 or args.steps < (2 if args.variable else 1) or args.repeats < 1 or args.device < 0:
        parser.error('need size >= 2, positive steps (>= 2 if variable) and repeats, nonnegative device')
    if not np.isfinite([args.dt, args.nu, args.gamma, args.initial_r]).all() or min(args.dt, args.nu) <= 0 or args.gamma < 0:
        parser.error('need finite dt > 0, nu > 0 and gamma >= 0')
    path = Path('runs/cuda_fem') / args.run_id / 'record.json'
    path.parent.mkdir(parents=True, exist_ok=False)
    try:
        record = benchmark(args)
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    except Exception as exc:
        path.with_name('failure.json').write_text(json.dumps(dict(config=vars(args), error=repr(exc)), indent=2))
        raise
    if not record['passed']:
        failures = [f'{k}={v:.3e} > {LIMITS[k]:.3e}' for k, v in record['max_errors'].items() if v > LIMITS[k]]
        raise SystemExit(f"{path}  CPU/GPU comparison failed: {', '.join(failures)}")
    error = record['max_errors']['velocity_mass_rel']
    print(f"{path}  median CPU/GPU step time ratio = {record['speedup']:.3f}, max relative velocity error = {error:.3e}")


if __name__ == '__main__':
    main()
