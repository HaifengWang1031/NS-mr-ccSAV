"""Replay rectangular Legendre fluxes and diagnostics on a shared workspace."""
from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import cupy as cp

from solver.cuda.blas import BatchBLAS
from solver.cuda.graph import GraphExecution


class FieldGraphs:
    """One private cuBLAS workspace for sequential operations on the same model.

    Each graph owns its scratch pool. Only the cuBLAS workspace is shared,
    with the same completion event covering all operations and stream changes.
    """

    def __init__(self, field_size: int, *, pair_size: int | None = None,
                 stage_size: int | None = None) -> None:
        self._sizes = {'flux': field_size, 'pair': pair_size, 'stage': stage_size}
        self._blas = BatchBLAS()
        self.matmul = self._blas.matmul
        self._execution = GraphExecution()
        self._device = cp.cuda.Device().id
        self._closed = False

    def record_ready(self) -> None:
        """Include fixed boundary uploads in the first cross-stream wait."""
        self._execution.record_ready()

    def run(self, slot: Literal['flux', 'pair', 'stage'],
            apply: Callable[[cp.ndarray], cp.ndarray], value: cp.ndarray) -> cp.ndarray:
        """Bind once on the private capture stream and replay on the caller's stream."""
        if self._closed:
            raise RuntimeError('The field workspace was closed')
        if (value.shape != (self._sizes[slot],) or value.dtype != cp.float64
                or value.device.id != self._device or cp.cuda.Device().id != self._device):
            raise ValueError('Expected a packed FP64 field on the active model device')

        def compute(fields: cp.ndarray) -> cp.ndarray:
            self._blas.bind()
            return apply(fields)

        with self._execution:
            return self._execution.replay(compute, value, slot=slot)

    def flux(self, assemble: Callable[[cp.ndarray], tuple[cp.ndarray, cp.ndarray | float]],
             velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        def packed(value: cp.ndarray) -> cp.ndarray:
            load, work = assemble(value)
            # A fixed wall contributes a device scalar. Copy it out with its
            # load so the next stage cannot overwrite either result.
            return cp.concatenate((load, work.reshape(1))) if isinstance(work, cp.ndarray) else load

        result = self.run('flux', packed, velocity)
        if result.size == velocity.size:
            return result, 0.
        return result[:-1], result[-1:].reshape(())

    def close(self) -> None:
        if not self._closed:
            self._execution.close()
            self._blas.close()
            self._closed = True
