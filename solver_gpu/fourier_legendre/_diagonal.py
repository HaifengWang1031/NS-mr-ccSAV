"""CUDA diagonal mode solves and fixed-shape channel transforms."""
from __future__ import annotations

from typing import Any

import cupy as cp
import numpy as np

from solver.fourier_legendre import FourierLegendreMHD
from solver.fourier_legendre.fields import Transforms
from solver.fourier_legendre.modes import Diagonal

from .._batch_blas import BatchBLAS
from .._cuda_graph import GraphExecution


class DeviceDiagonal(Diagonal):
    """Replay the three fixed-size maps. Shifts and input states remain dynamic."""

    def __init__(self, cpu: FourierLegendreMHD, graph: bool) -> None:
        super().__init__(cpu.space, cpu.modes, cpu.eta/cpu.nu, cp)
        self.graph = graph
        self._blas = BatchBLAS() if graph else None
        self._execution = GraphExecution() if graph else None
        self._stream = cp.cuda.get_current_stream()

    def matmul(self, left: Any, right: Any) -> Any:
        if self._blas is None:
            return left@right
        # CuPy rebinds the cuBLAS stream on every @, which is forbidden during
        # capture. Bind one private handle and use strided, row-major batches.
        self._blas.bind()
        shape = np.broadcast_shapes(left.shape[:-2], right.shape[:-2])

        def batch(a: cp.ndarray) -> cp.ndarray:
            matrix = a.shape[-2:]
            expanded = cp.broadcast_to(a, (*shape, *matrix))
            return cp.ascontiguousarray(expanded).reshape(1, -1, *matrix)

        out = self._blas.product(batch(left), batch(right))
        return out.reshape(*shape, *out.shape[-2:])

    def prepare(self, fields: Transforms, c: float, m: float) -> None:
        self._nonlinear = lambda v: fields.nonlinear(v, c, m)
        if self._execution is not None:
            q = cp.zeros(self.size, dtype=cp.float64)
            with self._execution:
                self._execution.capture(self._nonlinear, q, slot='flux')
                for count in (1, 2):
                    self._execution.capture(self._check_rows, cp.tile(q, count), slot=f'check-{count}')

    def _check_rows(self, q: cp.ndarray) -> cp.ndarray:
        return cp.stack(super().checks(q)).ravel()

    def checks(self, vectors: Any) -> tuple[Any, Any]:
        if self._execution is None:
            return super().checks(vectors)
        count = vectors.size//self.size
        with self._execution:
            # Arbitrary batches also use the private BLAS workspace.
            if count not in (1, 2):
                return super().checks(vectors)
            values = self._execution.replay(self._check_rows, vectors.ravel(), slot=f'check-{count}')
            rows = values.reshape(2, count, 2)
            return rows[0], rows[1]

    def nonlinear(self, vector: cp.ndarray) -> cp.ndarray:
        if self._execution is None:
            return self._nonlinear(vector)
        with self._execution:
            return self._execution.replay(self._nonlinear, vector, slot='flux')

    def close(self) -> None:
        if self._execution is not None:
            self._execution.close()
            self._execution = None
        else:
            self._stream.synchronize()
        if self._blas is not None:
            self._blas.close()
            self._blas = None
