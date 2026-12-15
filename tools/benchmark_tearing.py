"""Measure the approved wall-tearing resolutions before any long integration.

Keep physical coefficients, controller and initial magnetic layer fixed. Time
construction, first step and warm steps separately. Check per-stage errors,
field traces, double divergence, finite energy, and record the memory used.
"""
from __future__ import annotations

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter
from typing import Any

import numpy as np

from run_support.source import benchmark_provenance, digest
from solver.adaptivity import ScalarAmplitudeControl, integrate_adaptive
from solver.fourier_legendre import TearingModel, TearingParameters, create_model
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from tools.tearing import Case, RESOLUTIONS, publish


def measure(label: str, graph: bool, output: Path, *, compact: bool = False) -> None:
    import cupy as cp
    import_module('solver.fourier_legendre.cuda')  # Exclude lazy imports from setup time.
    k, n = RESOLUTIONS[label]
    case = Case(label, 'T1', 'cuda', 1., max_step=1.6/k, compact=compact)
    params = TearingParameters()
    folder = output/label
    folder.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = dict(status='started', graph=graph, job=os.environ.get('SLURM_JOB_ID'),
                                    config=case.config(), source=benchmark_provenance(Path(__file__), cuda=True),
                                    runner_sha256=digest(Path(__file__).with_name('tearing.py')))
    path = folder/'metrics.json'
    publish(path, manifest)
    print(f'{label} start K={k} n={n} graph={graph}', flush=True)
    sync = cp.cuda.get_current_stream().synchronize
    pool = cp.get_default_memory_pool()
    sync()
    free_start, total = cp.cuda.runtime.memGetInfo()
    tic = perf_counter()
    cpu = TearingModel(params.space(k, n), params, compact=case.compact)
    raw = cpu.initial()
    manifest['cpu_setup_s'] = perf_counter()-tic
    x = np.linspace(0., 2*np.pi/params.k, 64, endpoint=False)
    y = np.array([-4., 4.])
    psi = cpu.flux(raw, np.array([0., np.pi/params.k]), np.array([0.]))
    contrast = float(psi[0, 0]-psi[1, 0])
    print(f"{label} CPU tables {manifest['cpu_setup_s']:.3f}s, delta A={contrast:.12g}", flush=True)
    manifest.update(initial_contrast=contrast, cpu_max_rss_mib=getrusage(RUSAGE_SELF).ru_maxrss/1024,
                    available_gib=free_start/2**30, total_gib=total/2**30)
    publish(path, manifest)
    class PoolPeak(cp.cuda.MemoryHook):
        """Observe this process's default pool, including child graph pools."""

        def __init__(self) -> None:
            self.peak = self.reserved = 0

        def malloc_postprocess(self, **kwargs: Any) -> None:
            self.peak = max(self.peak, pool.used_bytes())
            self.reserved = max(self.reserved, pool.total_bytes())

    tracker = PoolPeak()
    tic = perf_counter()
    with tracker:
        gpu = create_model(cpu, backend='cuda', graph=graph)
    initial = gpu.upload_state(raw)
    sync()
    manifest['gpu_setup_s'] = perf_counter()-tic
    scheme = SDIRK3MRSAV(gamma=case.gamma)
    try:
        tic = perf_counter()
        with tracker:
            first = scheme.step(gpu, initial, case.step)
        sync()
        manifest['first_ms'] = (perf_counter()-tic)*1000.
        del first
        run = integrate_adaptive(gpu, scheme, initial, case.end, case.step,
                                 controller=case.control(), scalar_control=ScalarAmplitudeControl(case.r_limit),
                                 pause_requested=PauseAfter(16))
        sync()
        if run.status != 'paused' or run.accepted_steps != 16:
            raise ValueError(f'Short integration failed: {run.status}, {run.error}')
        end = gpu.download_state(run.final)
        u, v, _, by, _, _ = cpu.physical_fields(end, x, y)
        wall = float(np.max(np.abs([u, v, by, cpu.flux(end, x, y)])))
        stages = [s for step in run.stages for s in step]
        times = np.diff([a['elapsed_seconds'] for a in run.attempts])*1000
        nodes = run.diagnostics
        divergence = max(max(d['divergence_inf'], d['magnetic_divergence_inf']) for d in nodes)/16
        stage_div = max(s['divergence_inf'] for s in stages)/16
        residual = max(max(s['residual'], s['scalar_residual']) for s in stages)
        energy = [d['total_energy_integral'] for d in nodes]
        free, _ = cp.cuda.runtime.memGetInfo()
        manifest.update(setup_first_pool_peak_gib=tracker.peak/2**30,
                        setup_first_reserved_peak_gib=tracker.reserved/2**30,
                        pool_used_gib=pool.used_bytes()/2**30, pool_reserved_gib=pool.total_bytes()/2**30,
                        device_delta_gib=(free_start-free)/2**30, free_gib=free/2**30,
                        cpu_max_rss_mib=getrusage(RUSAGE_SELF).ru_maxrss/1024,
                        ms=times.tolist(), median_ms=float(np.median(times)),
                        accepted=run.accepted_steps, attempts=run.attempted_steps,
                        final_time=end.t, initial_energy=energy[0], final_energy=energy[-1],
                        wall=wall, div=max(divergence, stage_div), residual=residual,
                        max_r=max(abs(s['r']) for s in nodes))
        publish(path, manifest)
        if not (tracker.peak > 0 and np.isfinite(times).all() and abs(contrast-.002)<1.e-8
                and max(wall, divergence, stage_div, residual)<1.e-10
                and manifest['max_r'] <= case.r_limit and 0 < energy[-1] < energy[0]):
            raise ValueError(f'Numerical preflight failed for {label}')
        manifest['status'] = 'passed'
        publish(path, manifest)
        print(label, json.dumps({key: val for key,val in manifest.items()
                                if key not in ('source','config','ms')}), flush=True)
    finally:
        gpu.close()


class PauseAfter:
    def __init__(self, steps: int) -> None:
        self.remaining = steps

    def __call__(self) -> bool:
        self.remaining -= 1
        return self.remaining <= 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolution', required=True, choices=RESOLUTIONS)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--compact', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    measure(args.resolution, not args.eager, args.output, compact=args.compact)
