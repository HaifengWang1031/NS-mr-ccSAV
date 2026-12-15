"""Compare weak and pointwise divergence-free Legendre solvers on one forced vortex.

Run one configuration per explicit run ID, e.g.
python -m tools.benchmark_solenoidal --run-id vortex-strong --method strong --size 12
"""
from __future__ import annotations

import argparse
from functools import partial
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter
from typing import Any

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
import scipy

from run_support.source import benchmark_provenance
from solver.core import State
from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Array, Space
from solver.spectral.mass import TensorMass
from solver.spectral import create_model
from solver.spectral.solenoidal_model import SolenoidalModel


def _factors(z: Array) -> tuple[Array, Array, Array, Array]:
    """sin²(pi*z) and its first three derivatives on the unit interval."""
    p = np.pi
    return (np.sin(p*z)**2, p*np.sin(2*p*z), 2*p**2*np.cos(2*p*z), -4*p**3*np.sin(2*p*z))


def _vortex(x: Array, y: Array, nu: float) -> tuple[Array, Array, Array]:
    """Analytic velocity, viscosity plus pressure gradient, and advection at unit amplitude."""
    f, fx, fxx, fxxx = _factors(x)
    g, gy, gyy, gyyy = _factors(y)
    u, v = f*gy/8, -fx*g/8
    px = -.1*np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)
    py = -.1*np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)
    linear = np.stack((px-nu*(fxx*gy+f*gyyy)/8, py+nu*(fxxx*g+fx*gyy)/8))
    convection = np.stack((u*fx*gy+v*f*gyy, -u*fxx*g-v*fx*gy))/8
    return np.stack((u, v)), linear, convection


def _amplitude(t: float) -> float:
    return 1. + .25*np.sin(t)


def _initial_and_force(space: Space, nu: float, projection: str = 'direct') -> tuple[State, Array]:
    """Both methods start from exactly the same joint curl-space projection."""
    extra = 14
    x, _, y, _ = space.nodes(extra)
    values = _vortex(*np.meshgrid(x, y), nu)
    inverse = TensorMass(space)
    forces = np.stack([np.concatenate([inverse.solve(space.project(q, extra)) for q in pair])
                       for pair in values])
    projector = SolenoidalModel(space, nu, linear_solver=projection)
    initial = projector.stokes.solve_loads(
        np.stack([space.project(q, extra) for q in values[0]]).reshape(-1, 1),
        mass=1., viscosity=0.)[:, 0]
    return projector.state(0., initial), forces


def _error(space: Space, state: State, nu: float) -> float:
    x, wx, y, wy = space.nodes(extra=18)
    exact = _amplitude(state.t)*_vortex(*np.meshgrid(x, y), nu)[0]
    actual = np.stack([space.evaluate(coeff, x, y) for coeff in (state.u, state.v)])
    return float(np.sqrt(np.sum((actual-exact)**2 * np.outer(wy, wx))))


def _force(basis: Any, t: float) -> Any:
    a = _amplitude(t)
    return (.25*np.cos(t))*basis[0] + a*basis[1] + a*a*basis[2]


def _environment(source: dict[str, Any]) -> dict[str, Any]:
    """Preserve the original environment columns alongside the full provenance."""
    env = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, job=os.getenv('SLURM_JOB_ID'))
    if 'cuda' in source:
        env.update({k: source['cuda'][k] for k in ('gpu', 'cupy', 'mps')})
    return env


class _Benchmark:
    """One initialized device, model and initial projection for a vortex run."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.space = Space(args.size)
        self.scheme = SDIRK3MRSAV()
        initial, basis = _initial_and_force(self.space, args.nu, args.projection)
        self.cp: Any = None
        if args.device == 'cuda':
            import cupy as cp
            import_module('solver.spectral.cuda')  # Exclude lazy imports from setup time.
            self.cp = cp
            forces = cp.asarray(basis)
        else:
            import_module('solver.spectral.model')
            import_module('solver.spectral.mhd_lid')
            forces = basis

        force = partial(_force, forces)
        options = dict(linear_solver=args.linear_solver) if args.method == 'strong' else {}
        self.sync()
        start = perf_counter()
        self.model: Any = create_model(self.space, args.nu, force=force, backend=args.device,
                                       equation='solenoidal' if args.method == 'strong' else 'ns', **options)
        self.initial = self._initial_state(initial)
        self.sync()
        self.setup = perf_counter()-start
        self.history: list[dict[str, float]] = []
        self.maxima = {k: 0. for k in ('divergence_inf', 'continuity_residual', 'residual', 'scalar_residual')}

    def _initial_state(self, state: State) -> Any:
        return self.model.upload_state(state) if self.cp else state

    def sync(self) -> None:
        if self.cp:
            self.cp.cuda.get_current_stream().synchronize()

    def sample(self, step: int, current: Any) -> None:
        diag = self.model.diagnostics(current)
        host = self.model.download_state(current) if self.cp else current
        error = _error(self.space, host, self.args.nu)
        self.history.append(dict(step=step, t=host.t, velocity_l2_error=error, **diag))
        if self.cp:
            self.history[-1]['pool_used_bytes'] = self.cp.get_default_memory_pool().used_bytes()

    def prescribed(self) -> dict[str, Any]:
        args, current = self.args, self.initial
        timings = []
        for i in range(args.steps):
            h = args.dt * ((.8, 1.2)[i%2] if args.variable else 1.)
            start = perf_counter()
            trial = self.scheme.step(self.model, current, h)
            self.sync()
            timings.append(perf_counter()-start)
            current = trial.state
            for name in self.maxima:
                values = [getattr(stage, name) for stage in trial.stages]
                if not np.isfinite(values).all():
                    raise FloatingPointError(f'nonfinite {name} at step {i+1}')
                self.maxima[name] = max(self.maxima[name], *values)
            if (i+1) % args.sample == 0 or i+1 == args.steps or i == 0:
                self.sample(i+1, current)
        return dict(advance_s=sum(timings), first_step_s=timings[0], step_s=timings,
                    median_step_ms=1e3*float(np.median(timings[args.warmup:])))

    def adaptive(self) -> dict[str, Any]:
        args = self.args
        # A stage failure may stop before all four solves. Read actual host counters
        # at each attempt boundary, without changing the controller's records.
        metrics = getattr(self.model, 'performance_metrics', None)
        counters = [metrics()] if metrics else []
        start = perf_counter()
        result = integrate_adaptive(
            self.model, self.scheme, self.initial, args.adaptive_until, args.dt,
            controller=PIController(atol=args.atol, rtol=args.rtol),
            scalar_control=ScalarErrorControl(atol=args.scalar_atol, gamma=self.scheme.gamma),
            on_attempt=(lambda _: counters.append(metrics())) if metrics else None,
        )
        self.sync()
        elapsed = perf_counter()-start
        if result.status != 'complete':
            raise RuntimeError(result.error)
        for name in self.maxima:
            self.maxima[name] = max(stage[name] for stages in result.stages for stage in stages)
        self.sample(result.accepted_steps, result.final)
        attempts = []
        for i, trial in enumerate(result.attempts):
            # Nonfinite error estimates and absent PI history are null in JSON.
            row = {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in trial.items()}
            if counters:
                row.update({k: value-counters[i][k] for k, value in counters[i+1].items()})
            attempts.append(row)
        return dict(advance_s=elapsed, attempts=attempts, accepted_steps=result.accepted_steps,
                    rejected_steps=result.attempted_steps-result.accepted_steps)


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = benchmark_provenance(Path(__file__), cuda=args.device == 'cuda')
    case = _Benchmark(args)
    try:
        timing = case.prescribed() if args.adaptive_until is None else case.adaptive()
        metrics = case.model.performance_metrics() if hasattr(case.model, 'performance_metrics') else {}
        return dict(config=vars(args), environment=_environment(source), source_sha256=source['code_sha256'],
                    provenance=source, setup_s=case.setup, total_s=case.setup+timing['advance_s'], **timing,
                    stage_max=case.maxima, samples=case.history, solver_metrics=metrics)
    finally:
        if hasattr(case.model, 'close'):
            case.model.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--method', choices=('strong', 'weak'), required=True)
    parser.add_argument('--linear-solver', choices=('direct', 'woodbury'), default=None,
                        help='Strong-space Stokes solver (default: direct)')
    parser.add_argument('--projection', choices=('direct', 'woodbury'), default='direct',
                        help='Shared CPU initial projection, outside the timed region')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--size', type=int, default=12)
    parser.add_argument('--nu', type=float, default=.01)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--dt', type=float, default=.01)
    parser.add_argument('--sample', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=3)
    stepping = parser.add_mutually_exclusive_group()
    stepping.add_argument('--variable', action='store_true')
    stepping.add_argument('--adaptive-until', type=float, metavar='T',
                          help='Use joint PI control until T with --dt as initial proposal')
    parser.add_argument('--atol', type=float, default=1e-9)
    parser.add_argument('--rtol', type=float, default=1e-7)
    parser.add_argument('--scalar-atol', type=float, default=1e-8)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.run_id):
        parser.error('expected a single safe run ID')
    if args.method == 'weak' and args.linear_solver is not None:
        parser.error('--linear-solver applies only to --method strong')
    if args.method == 'strong' and args.linear_solver is None:
        args.linear_solver = 'direct'
    if (args.size < 3 or not np.isfinite([args.dt, args.nu]).all() or min(args.dt, args.nu) <= 0.
            or (args.adaptive_until is None and not (1 <= args.warmup < args.steps and args.sample >= 1))):
        parser.error('invalid time, viscosity, size or sampling options')
    if args.adaptive_until is not None:
        controls = [args.adaptive_until, args.atol, args.rtol, args.scalar_atol]
        if (not np.isfinite(controls).all() or min(args.adaptive_until, args.scalar_atol) <= 0.
                or min(args.atol, args.rtol) < 0. or args.atol + args.rtol == 0.):
            parser.error('invalid endpoint or error tolerances')
    target = Path('runs/solenoidal')/args.run_id
    target.mkdir(exist_ok=False, parents=True)
    result = run(args)
    (target/'record.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    print(target, 'total_s', result['total_s'], result['stage_max'], result['samples'][-1])


if __name__ == '__main__':
    main()
