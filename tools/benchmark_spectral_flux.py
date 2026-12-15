"""Paired nonlinear kernel and fixed-step SDIRK3-mr-ccSAV benchmark.

Run with the same arguments and different --run-id in both revisions.
The standalone nonlinear timing reuses one packed initial state. Full steps
include integration diagnostics and start from the same state on every pass.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any

import numpy as np

from run_support.source import benchmark_provenance, digest
from solver.core import State
from solver.fourier import FourierMHD, FourierModel, FourierSpace, MHDState
from solver.integrate import Result, integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD, LegendreMHDState
from solver.spectral.mhd_lid import LegendreMHDLid
from solver.spectral.solenoidal import curl_basis
from solver.spectral.solenoidal_lifting import SolenoidalLid
from solver.spectral.solenoidal_model import SolenoidalModel

CASES = ('fourier-ns', 'fourier-mhd', 'legendre-ns', 'legendre-ns-lid',
         'legendre-mhd', 'legendre-mhd-lid')
NU, ETA, B0 = .01, .02, .1


def _problem(case: str, n: int, cuda: bool) -> tuple[Any, Any]:
    ns: Any = FourierModel
    mhd: Any = FourierMHD
    wall: Any = SolenoidalModel
    plasma: Any = LegendreMHD
    driven: Any = LegendreMHDLid
    if cuda:
        from solver.fourier.cuda import CudaFourier, CudaFourierMHD
        from solver.spectral.cuda import CudaLegendreMHD, CudaLegendreMHDLid, CudaSolenoidalSpectral
        ns, mhd = CudaFourier, CudaFourierMHD
        wall, plasma, driven = CudaSolenoidalSpectral, CudaLegendreMHD, CudaLegendreMHDLid

    state: Any
    if case.startswith('fourier'):
        grid = FourierSpace(n, n)
        x, y = grid.x, grid.y
        wave = np.cos(2*x+3*y)
        u, v = .12+np.sin(y)+.3*wave, -.04-np.sin(x)-.2*wave
        if case == 'fourier-ns':
            model = ns(grid, NU)
            state = State(0., u, v)
        else:
            model = mhd(grid, NU, ETA)
            h = np.sin(3*x-y)
            b = np.stack((.1+np.sin(2*y)-.2*h, -.15+np.sin(x)-.6*h))
            state = MHDState(0., u, v, magnetic=b)
    else:
        space = Space(n)
        # Same homogeneous curl coefficients for both wall conditions and both equations.
        stream = np.zeros((n-2, n-2))
        stream[:2, :2] = [[.2, -.08], [.05, .03]]
        u, v = (curl_basis(space) @ stream.ravel()).reshape(2, n, n)
        if 'mhd' in case:
            a = np.zeros((n, n))
            a[:2, :2] = [[.04, .01], [-.02, .007]]
            state = LegendreMHDState(0., u, v, a)
            model = (driven(space, NU, ETA, vertical_field=B0, linear_solver='woodbury')
                     if case.endswith('lid') else plasma(space, NU, ETA, linear_solver='woodbury'))
        else:
            lid = SolenoidalLid(space) if case.endswith('lid') else None
            model = wall(space, NU, lifting=lid, linear_solver='woodbury')
            state = State(0., u, v)
    return model, model.upload_state(state) if cuda else state


def _fields(case: str, space: Any, state: Any) -> dict[str, np.ndarray]:
    """Physical totals on the periodic grid or (n+2) Gauss nodes, in [y, x] order."""
    if case.startswith('fourier'):
        result = dict(velocity=np.stack((state.u, state.v)))
        if case == 'fourier-mhd':
            result['magnetic'] = state.magnetic
        return result
    x, _, y, _ = space.nodes(extra=2)
    velocity = np.stack([space.evaluate(c, x, y) for c in (state.u, state.v)])
    if case.endswith('lid'):
        velocity += np.stack(SolenoidalLid(space).velocity(x, y))
    result = dict(velocity=velocity)
    if 'mhd' in case:
        vx, vy = space.velocity_values(x, y)
        dx, dy = space.velocity_derivatives(x, y)
        b = np.stack((dy.T @ state.a.T @ vx, -vy.T @ state.a.T @ dx))
        if case.endswith('lid'):
            b[1] += B0
        result['magnetic'] = b
    return result


def _outputs(case: str, model: Any, run: Result, cuda: bool) -> dict[str, np.ndarray]:
    final = model.download_state(run.final) if cuda else run.final
    arrays = _fields(case, model.space, final)
    if case != 'fourier-mhd':
        stage = run.final_stages[-1]
        # Fourier exports real samples, Legendre exports zero-mean pressure coefficients.
        if cuda:
            p = (model.download_stage_pressure(stage) if hasattr(model, 'download_stage_pressure')
                 else stage.pressure.get())
        else:
            p = stage.pressure
        arrays['pressure'] = p
    arrays['time'] = np.asarray(run.times)
    for key in run.diagnostics[0]:
        arrays['node_'+key] = np.array([row[key] for row in run.diagnostics])
    for key in ('residual', 'scalar_residual', 'divergence_inf', 'continuity_residual', 'r'):
        arrays['stage_'+key] = np.array([[s[key] for s in row] for row in run.stages])
    return arrays


def _measure(case: str, n: int, path: Path, args: argparse.Namespace) -> dict[str, Any]:
    cuda = args.backend == 'cuda'
    if cuda:
        import cupy as cp

    def clock() -> float:
        if cuda:
            cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    scheme = SDIRK3MRSAV(gamma=1.)
    model, initial = _problem(case, n, cuda)
    try:
        z = model.vector(initial)
        # Time the actual device stage operator, including wall work, without uploads.
        flux = (model._sdirk3_mrsav_device(initial).nonlinear if cuda
                else model.stage_momentum().nonlinear_with_lifting)
        load, work = flux(z)
        arrays = dict(initial=cp.asnumpy(z) if cuda else z.copy(),
                      nonlinear=cp.asnumpy(load) if cuda else load.copy(), lifting_work=np.asarray(float(work)))
        if not np.any(arrays['nonlinear']):
            raise RuntimeError('Expected nonzero convection')
        scheme.step(model, initial, args.dt)
        durations: list[float] = []
        steps: list[float] = []
        grid = [args.dt]*args.steps
        for i in range(args.repeat+1):
            start = clock()
            for _ in range(args.calls):
                flux(z)
            nonlinear_ms = 1000*(clock()-start)/args.calls
            start = clock()
            run = integrate(model, scheme, initial, grid)
            step_ms = 1000*(clock()-start)/args.steps
            if run.status != 'complete' or len(run.stages) != args.steps:
                raise RuntimeError(f'Incomplete {case} at t={run.final.t}: {run.error}')
            if i:  # Omit one complete warm-up batch, including diagnostics.
                durations.append(nonlinear_ms)
                steps.append(step_ms)
        arrays.update(_outputs(case, model, run, cuda))
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ArithmeticError(f'Nonfinite {case} result')
        np.savez(path, **arrays)
        return dict(nonlinear_ms=durations, step_ms=steps, sha256=digest(path),
                    space=model.space.metadata() if case.startswith('fourier') else dict(
                        modes=n, linear_solver='woodbury', gauss_samples=n+2))
    finally:
        if hasattr(model, 'close'):
            model.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--fourier-sizes', nargs='+', type=int, default=[128, 256])
    p.add_argument('--legendre-sizes', nargs='+', type=int, default=[32, 64])
    p.add_argument('--dt', type=float, default=.001)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--calls', type=int, default=12)
    args = p.parse_args()
    if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.run_id)
            or not 0 < args.dt < float('inf') or min(args.steps, args.repeat, args.calls) < 1
            or min(args.fourier_sizes) < 16 or min(args.legendre_sizes) < 6
            or any(len(set(x)) != len(x) for x in (args.cases, args.fourier_sizes, args.legendre_sizes))):
        p.error('Use a simple ID, unique cases/sizes, Fourier n>=16, Legendre n>=6 and positive controls')
    folder = Path('runs/spectral_flux')/args.run_id
    folder.mkdir(parents=True, exist_ok=False)
    rows: dict[str, Any] = {}
    info = dict(format='spectral-flux-v1', config=vars(args), job=os.getenv('SLURM_JOB_ID'),
                physics=dict(nu=NU, eta=ETA, vertical_lid_field=B0, gamma=1., scheme=SDIRK3MRSAV.name),
                source=benchmark_provenance(Path(__file__), cuda=args.backend == 'cuda'), results=rows)
    for case in args.cases:
        for n in args.fourier_sizes if case.startswith('fourier') else args.legendre_sizes:
            tag = f'{case}-{n}'
            row = _measure(case, n, folder/f'{tag}.npz', args)
            rows[tag] = row
            print(f"{tag}: {np.median(row['nonlinear_ms']):.5g} ms/flux "
                  f"{np.median(row['step_ms']):.5g} ms/step", flush=True)
    tmp = folder/'manifest.tmp'
    tmp.write_text(json.dumps(info, allow_nan=False, indent=2)+'\n')
    tmp.replace(folder/'manifest.json')


if __name__ == '__main__':
    main()
