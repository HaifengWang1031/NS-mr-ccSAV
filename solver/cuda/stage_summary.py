"""Transfer layout and host checks for one CUDA trial. No CUDA import on the reader path."""
from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from solver.core import Stage

if TYPE_CHECKING:
    import cupy as cp


class StageSummary[T](NamedTuple):
    """Same field order for packing device scalars and reading host floats."""
    predictor: T
    first: T
    r: T
    factor: T
    residual: T
    divergence: T
    scalar_residual: T
    stage_ok: T
    solve_ok: T
    solve_residual: T
    solve_constraint: T
    continuity: T | None = None

    def pack(self: StageSummary[cp.ndarray]) -> cp.ndarray:
        import cupy as cp

        # MAC continuity equals physical divergence. Transfer it only once.
        values = self[:-1] if self.continuity is None else (*self[:-1], self.continuity)
        if any(value.ndim != 0 for value in values):
            raise ValueError('Expected one device scalar per stage metric')
        row = cp.empty(len(values), dtype=cp.float64)
        _pack_scalars(len(values))(*values, row)
        return row


@cache
def _pack_scalars(count: int) -> cp.ElementwiseKernel:
    """Copy all scalar metrics in one launch, preserving the named tuple order."""
    import cupy as cp

    names = StageSummary._fields[:count]
    inputs = ', '.join(('bool ' if name.endswith('_ok') else 'float64 ') + name for name in names)
    stores = ' '.join(f'row[{i}] = {name};' for i, name in enumerate(names))
    # Scalar inputs give exactly one writer. Only the output is a vector.
    return cp.ElementwiseKernel(inputs, 'raw float64 row', stores, f'pack_stage_{count}')


class PendingStage(NamedTuple):
    """A device pressure and one packed diagnostic row pending trial completion."""

    pressure: cp.ndarray
    metrics: cp.ndarray
    divergence: cp.ndarray | None = None  # MAC scalar or Fourier per-field values for node diagnostics.


def download_stage_records(stages: list[PendingStage], *, backend: str, equation: str = 'Stokes',
                           constraint: str = 'continuity') -> list[Stage]:
    """Transfer the complete trial's scalar rows once, retaining device pressure arrays."""
    import cupy as cp

    rows = cp.stack([stage.metrics for stage in stages]).get()
    return checked_stage_records(rows, (stage.pressure for stage in stages),
                                 backend=backend, equation=equation, constraint=constraint)


def checked_stage_records(rows: np.ndarray, pressures: Iterable[cp.ndarray], *,
                          backend: str, equation: str = 'Stokes',
                          constraint: str = 'continuity') -> list[Stage]:
    """Decode one transfer of scalar summaries. The model computes both validity flags.

    Pressures stay on device. Only MAC omits the independent continuity metric.
    Report the first failed solve before checking the stage it produced.
    """
    records = []
    for index, (row, pressure) in enumerate(zip(rows, pressures, strict=True), 1):
        s = StageSummary(*map(float, row))
        continuity = s.divergence if s.continuity is None else s.continuity
        if not s.solve_ok:
            raise RuntimeError(f'{backend} {equation} residual={s.solve_residual:.3e}, '
                               f'{constraint}={s.solve_constraint:.3e} at stage {index}')
        if not s.stage_ok:
            raise RuntimeError(f'{backend} SAV stage residuals {s.residual:.3e}, {s.scalar_residual:.3e}, '
                               f'continuity {continuity:.3e}, divergence {s.divergence:.3e} at stage {index}')
        records.append(Stage(pressure, s.residual, s.divergence, s.r,
                             scalar_residual=s.scalar_residual, continuity_residual=continuity,
                             correction_predictor=s.predictor, corrections=[s.first, s.r],
                             frozen_factor=s.factor))
    return records
