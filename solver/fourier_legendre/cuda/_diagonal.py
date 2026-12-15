"""CUDA diagonal mode solves and fixed-shape channel transforms."""
from __future__ import annotations

from typing import Any

import cupy as cp
import numpy as np

from solver.fourier_legendre import FourierLegendreMHD
from solver.fourier_legendre._compact_diagonal import CompactDiagonal
from solver.fourier_legendre._compact_modes import CompactModes
from solver.fourier_legendre.fields import Transforms
from solver.fourier_legendre.modes import Diagonal

from solver.cuda.blas import BatchBLAS
from solver.cuda.graph import GraphExecution


class DeviceDiagonal(Diagonal):
    """Replay the three fixed-size maps. Shifts and input states remain dynamic."""

    def __init__(self, cpu: FourierLegendreMHD, graph: bool) -> None:
        assert not isinstance(cpu.modes, CompactModes)
        super().__init__(cpu.space, cpu.modes, cpu.eta/cpu.nu, cp)
        # The partner permutation may have made the row map strided. Convert
        # it once, before any graph reserves its own temporary storage.
        self.transverse = cp.ascontiguousarray(self.transverse)
        self._setup_device(graph)

    def _setup_device(self, graph: bool) -> None:
        self.graph = graph
        self._blas = BatchBLAS() if graph else None
        self._execution = GraphExecution() if graph else None
        self._stream = cp.cuda.get_current_stream()

    def rows(self, vector: cp.ndarray, maps: cp.ndarray) -> cp.ndarray:
        """Apply one map per mode, sharing it across all right-hand sides.

        The load projection uses the transpose of the synthesis table. Both
        directions use its original storage. Only small vectors are rearranged.
        """
        if self._blas is None:
            return super().rows(vector, maps)
        self._blas.bind()
        batched = vector.ndim == maps.ndim
        rows = cp.moveaxis(vector, 0, -2) if batched else vector[..., None, :]
        left = cp.ascontiguousarray(rows).reshape(1, -1, *rows.shape[-2:])
        transposed = not maps.flags.c_contiguous and maps.swapaxes(-1, -2).flags.c_contiguous
        table = maps.swapaxes(-1, -2) if transposed else cp.ascontiguousarray(maps)
        right = table.reshape(1, -1, *table.shape[-2:])
        if left.shape[1] != right.shape[1] or left.shape[-1] != maps.shape[-2]:
            raise ValueError('Incompatible channel row maps')
        product = self._blas.product(left, right, transpose_b=transposed)
        out = product.reshape(*rows.shape[:-1], maps.shape[-1])
        return cp.moveaxis(out, -2, 0) if batched else out[..., 0, :]

    def matmul(self, left: Any, right: Any) -> Any:
        if self._blas is None:
            return left@right
        # CuPy rebinds the cuBLAS stream on every @, which is forbidden during
        # capture. Bind one private handle and use strided, row-major batches.
        self._blas.bind()
        if left.ndim == right.ndim == 2:
            return self._blas.matmul(left, right)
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


class CompactDeviceDiagonal(DeviceDiagonal, CompactDiagonal):
    """Share graph execution and BLAS with the dense layout, with factored row maps."""

    def __init__(self, cpu: FourierLegendreMHD, graph: bool) -> None:
        assert isinstance(cpu.modes, CompactModes)
        CompactDiagonal.__init__(self, cpu.space, cpu.modes, cpu.eta/cpu.nu, cp)
        self._setup_device(graph)
