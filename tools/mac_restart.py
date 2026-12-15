"""Check natural-node MAC restart on the same CPU or CUDA backend.

Advance an unforced unit cavity to a cumulative accepted-step count. Compare
the same initial condition and PI controls across process boundaries. The
absolute end time is a distant guard, never a reason to clip a checkpoint step.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import uuid4

import numpy as np

from run_support import mac_checkpoint
from run_support.source import benchmark_provenance
from solver.adaptivity import (
    AdaptiveContinuation,
    AdaptiveResult,
    PIController,
    ScalarErrorControl,
    integrate_adaptive,
)
from solver.mac import create_model
from solver.mac.grid import MACGrid
from solver.mac.wall_stokes import WallReducedStokes
from solver.mac_ns import MACNavierStokes
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

if TYPE_CHECKING:
    from solver.mac.cuda import CudaMAC

NU = 0.01
GAMMA = 1.0
INITIAL_STEP = 0.008
END_TIME = 20.0
CONTROL = PIController(atol=1.0e-9, rtol=1.0e-6, max_step=INITIAL_STEP)
SCALAR = ScalarErrorControl(atol=1.0e-7, gamma=GAMMA)


class _Cavity(NamedTuple):
    model: MACNavierStokes | CudaMAC
    xp: ModuleType
    config: dict[str, Any]


def setup(n: int, device: str) -> _Cavity:
    grid = MACGrid(n, n)
    source = benchmark_provenance(Path(__file__), cuda=device == 'cuda')
    config = dict(
        n=n,
        nu=NU,
        gamma=GAMMA,
        scheme=SDIRK3MRSAV.name,
        device=device,
        controller=asdict(CONTROL),
        scalar_control=asdict(SCALAR),
        initial_step=INITIAL_STEP,
        end_time=END_TIME,
        strict_snapshots=False,
        source_sha256=source['code_sha256'],
        source=source,
    )
    if device == 'cuda':
        import cupy as cp

        return _Cavity(create_model(grid, NU, backend='cuda'), cp, config)
    return _Cavity(create_model(grid, NU, stokes_backend=WallReducedStokes(grid)), np, config)


def initial_state(model: MACNavierStokes | CudaMAC, xp: ModuleType) -> Any:
    """Discrete curl of 64 [x (1-x) y (1-y)]² on square MAC grids."""
    grid = model.grid
    n = grid.nx
    x = xp.arange(n + 1, dtype=xp.float64) / n
    f = (4 * x * (1 - x)) ** 2
    packed = xp.empty(grid.size, dtype=xp.float64)
    u = packed[: grid.nu].reshape(n, n - 1)
    v = packed[grid.nu :].reshape(n - 1, n)
    xp.multiply((0.25 * xp.diff(f) / grid.hx)[:, None], f[None, 1:-1], out=u)
    xp.negative(u.T, out=v)
    return model.state(0.0, packed, 0.0)


def restore(directory: Path, model: MACNavierStokes | CudaMAC,
            config: dict[str, Any]) -> tuple[Any, AdaptiveContinuation, str]:
    """Check all committed blocks in order. A broken chain cannot be shortened on restart."""
    path, row, digest = mac_checkpoint.committed_blocks(directory)[-1]
    last = row['nodes'][-1]
    state, history = mac_checkpoint.load_checkpoint(path, model, config)
    if asdict(history) != row['continuation'] or state.t != last['t'] or state.r != last['r']:
        raise ValueError('State and record disagree')
    return state, history, digest


def publish(directory: Path, model: MACNavierStokes | CudaMAC,
            result: AdaptiveResult, record: dict[str, Any]) -> str:
    """Publish one complete checkpoint and its observations by a single directory rename."""
    started = perf_counter()
    number = record['continuation']['accepted_steps']
    destination = directory / f'block-{number:08d}'
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=directory, prefix='.tmp-') as temp:
        block = Path(temp)
        path = block / 'checkpoint.h5'
        mac_checkpoint.save_checkpoint(path, model, result, record['config'])
        state, history = mac_checkpoint.read_checkpoint(path, record['config'])
        if state.t != result.final.t or state.r != result.final.r or history != result.continuation:
            raise RuntimeError('Checkpoint round-trip failed')
        record.update(
            checkpoint_bytes=path.stat().st_size,
            checkpoint_sha256=mac_checkpoint.checksum(path),
            write_seconds=perf_counter() - started,
        )
        metadata = block / 'record.json'
        metadata.write_text(json.dumps(record, allow_nan=False, sort_keys=True) + '\n')
        digest = mac_checkpoint.checksum(metadata)
        (block / 'record.sha256').write_text(digest + '\n')
        block.rename(destination)
    print(
        f'Committed {number} at t={state.t:.15g}, {history.attempted_steps} attempts, '
        f'{record["compute_seconds"]:.2f}s compute, {record["write_seconds"]:.2f}s checkpoint',
        flush=True,
    )
    return digest


def node(result: AdaptiveResult, xp: ModuleType) -> dict[str, Any]:
    history = result.continuation
    assert history is not None
    live = reserved = free = None
    if xp is not np:
        pool = xp.get_default_memory_pool()
        live, reserved = pool.used_bytes(), pool.total_bytes()
        free = xp.cuda.runtime.memGetInfo()[0]
    diag = result.diagnostics[-1]
    return dict(
        index=history.accepted_steps,
        t=result.final.t,
        r=result.final.r,
        kinetic=diag['kinetic'],
        divergence_inf=diag['divergence_inf'],
        max_residual=max(s.residual for s in result.final_stages),
        max_scalar_residual=max(s.scalar_residual for s in result.final_stages),
        max_divergence=max(s.divergence_inf for s in result.final_stages),
        next_step=history.step,
        pool_used_bytes=live,
        pool_reserved_bytes=reserved,
        gpu_free_bytes=free,
    )


@dataclass
class _BlockRecorder:
    """Buffer retries and accepted nodes until the next checkpoint is published."""

    directory: Path
    cavity: _Cavity
    stop: int
    interval: int
    start_step: int
    start_time: float
    parent_sha256: str | None
    session: str = field(default_factory=lambda: uuid4().hex, init=False)
    nodes: list[dict[str, Any]] = field(default_factory=list, init=False)
    attempts: list[dict[str, Any]] = field(default_factory=list, init=False)
    started: float = field(default_factory=perf_counter, init=False)

    def on_attempt(self, values: dict[str, float | bool | str]) -> None:
        # The first attempt has no PI history. JSON uses null for missing values.
        self.attempts.append({
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in values.items()
            if k not in ('elapsed_seconds', 'cpu_seconds')
        })

    def on_advance(self, result: AdaptiveResult) -> None:
        history = result.continuation
        assert history is not None
        step = history.accepted_steps
        self.nodes.append(node(result, self.cavity.xp))
        if step % 50 == 0:
            print(
                f'accepted={step} t={result.final.t:.9g} rejected={history.attempted_steps - step} '
                f'pool={self.nodes[-1]["pool_reserved_bytes"]}',
                flush=True,
            )
        if step != self.stop and step - self.start_step != self.interval:
            return
        record = dict(
            schema=1,
            run_id=self.directory.name,
            session=self.session,
            job_id=os.getenv('SLURM_JOB_ID', 'local'),
            config=self.cavity.config,
            parent_sha256=self.parent_sha256,
            start_step=self.start_step,
            start_time=self.start_time,
            continuation=asdict(history),
            nodes=self.nodes,
            attempts=self.attempts,
            compute_seconds=perf_counter() - self.started,
        )
        # Advance the committed boundary only after successful publication.
        self.parent_sha256 = publish(self.directory, self.cavity.model, result, record)
        self.nodes.clear()
        self.attempts.clear()
        self.start_step, self.start_time, self.started = step, result.final.t, perf_counter()

    def finished(self) -> bool:
        return self.start_step == self.stop


def advance(directory: Path, n: int, device: str, stop: int, interval: int, resume: bool) -> None:
    cavity = setup(n, device)
    history: AdaptiveContinuation | None = None
    parent: str | None = None
    if resume:
        state, history, parent = restore(directory, cavity.model, cavity.config)
    else:
        state = initial_state(cavity.model, cavity.xp)
    previous = history.accepted_steps if history else 0
    if stop <= previous:
        raise ValueError('Target must exceed the last committed count')
    print(f'{directory} {device} {n}x{n} accepted {previous} -> {stop}', flush=True)
    recorder = _BlockRecorder(directory, cavity, stop, interval, start_step=previous,
                              start_time=state.t, parent_sha256=parent)

    outcome = integrate_adaptive(
        cavity.model,
        SDIRK3MRSAV(GAMMA),
        state,
        None,
        INITIAL_STEP,
        end_time=END_TIME,
        controller=CONTROL,
        scalar_control=SCALAR,
        retain_history=False,
        continuation=history,
        on_attempt=recorder.on_attempt,
        on_advance=recorder.on_advance,
        pause_requested=recorder.finished,
    )
    if outcome.status != 'paused' or not recorder.finished():
        raise RuntimeError(f'Incomplete at t={outcome.final.t}: {outcome.error or outcome.status}')
    print(f'Finished {stop} accepted steps at t={outcome.final.t:.15g}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--size', type=int, default=32)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--stop-after', type=int, required=True)
    parser.add_argument('--checkpoint-every', type=int, default=250)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Expected one run directory name')
    if not 0 < args.stop_after * CONTROL.max_step < END_TIME or args.checkpoint_every < 1:
        parser.error('Invalid accepted-step limit or interval')
    path = Path('runs/mac_restart') / args.run_id
    if not args.resume:
        path.mkdir(parents=True, exist_ok=False)
    with (path / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        advance(path, args.size, args.device, args.stop_after, args.checkpoint_every, args.resume)


if __name__ == '__main__':
    main()
