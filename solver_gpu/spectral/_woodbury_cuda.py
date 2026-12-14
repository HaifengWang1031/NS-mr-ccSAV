"""Private cuBLAS workspaces and graph replay for Legendre solves and fluxes."""
from __future__ import annotations

from collections.abc import Callable
from weakref import finalize

import cupy as cp
import numpy as np
from nvmath.bindings import cublas

_ONE = np.array(1., dtype=np.float64)
_MINUS_ONE = np.array(-1., dtype=np.float64)
_ZERO = np.array(0., dtype=np.float64)


def _pointers(batch: cp.ndarray) -> cp.ndarray:
    """Device addresses of the contiguous matrices in a cuBLAS batch."""
    return cp.arange(len(batch), dtype=np.uintp)*np.uintp(batch.strides[0]) + np.uintp(batch.data.ptr)


class BatchBLAS:
    """Private cuBLAS handle with a fixed workspace for graph capture and replay."""

    def __init__(self) -> None:
        self.handle = cublas.create()
        self._free = finalize(self, cublas.destroy, self.handle)
        self._workspace = cp.empty(32 << 20, dtype=cp.uint8)
        self._stream: int | None = None

    def close(self) -> None:
        if self._free.alive:
            self._free()
            del self._workspace

    def bind(self) -> None:
        stream = cp.cuda.get_current_stream().ptr
        if self._stream != stream:
            cublas.set_stream(self.handle, stream)
            # set_stream resets the workspace, so always bind it second.
            cublas.set_workspace(self.handle, self._workspace.data.ptr, self._workspace.nbytes)
            self._stream = stream

    def product(self, a: cp.ndarray, b: cp.ndarray, *, transpose_a: bool = False,
                transpose_b: bool = False, subtract_from: cp.ndarray | None = None) -> cp.ndarray:
        """Multiply contiguous (parity, RHS, rows, columns) batches in row-major order."""
        m, k = a.shape[-2:][::-1] if transpose_a else a.shape[-2:]
        n = b.shape[-2] if transpose_b else b.shape[-1]
        if subtract_from is None:
            out = cp.empty((*a.shape[:2], m, n), dtype=cp.float64)
            alpha, beta = _ONE, _ZERO
        else:
            out = subtract_from
            alpha, beta = _MINUS_ONE, _ONE
        # Column-major cuBLAS sees C.T = B.T A.T with the same transpose flags.
        op_a = cublas.Operation.T if transpose_a else cublas.Operation.N
        op_b = cublas.Operation.T if transpose_b else cublas.Operation.N
        cublas.dgemm_strided_batched(
            self.handle, op_b, op_a, n, m, k, alpha.ctypes.data,
            b.data.ptr, b.shape[-1], k*n, a.data.ptr, a.shape[-1], m*k,
            beta.ctypes.data, out.data.ptr, n, m*n, a.shape[0]*a.shape[1],
        )
        return out


class BoundaryCholesky:
    """Keep the Cholesky factors and their cuBLAS device pointer table together."""

    def __init__(self, lower: cp.ndarray) -> None:
        self._lower = lower
        self._pointers = _pointers(lower)

    def update(self, lower: cp.ndarray) -> None:
        # Captured solves keep using the same table and factor addresses.
        self._lower[...] = lower

    def solve_in_place(self, blas: BatchBLAS, rhs: cp.ndarray) -> None:
        """Overwrite each boundary RHS with the solution of L L.T w = rhs."""
        blocks, columns, width = rhs.shape
        rhs_pointers = _pointers(rhs)
        # cuBLAS sees the C-order lower factor as upper L.T and each RHS
        # matrix as a column-major (width, columns) array.
        for op in (cublas.Operation.T, cublas.Operation.N):
            cublas.dtrsm_batched(
                blas.handle, cublas.SideMode.LEFT, cublas.FillMode.UPPER, op,
                cublas.DiagType.NON_UNIT, width, columns, _ONE.ctypes.data,
                self._pointers.data.ptr, width, rhs_pointers.data.ptr, width, blocks,
            )


class _PairGraph:
    """Replay a fixed-shape array transformation with private scratch storage."""

    def __init__(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray) -> None:
        self._input = cp.empty_like(rhs, order='F')
        self._input[...] = rhs
        # Intermediate arrays die during capture. Their addresses must remain
        # reserved for replay even if the application clears its own free blocks.
        self._pool = cp.cuda.MemoryPool(cp.cuda.get_allocator())
        self._capture = cp.cuda.Stream(non_blocking=True)
        self._capture.wait_event(cp.cuda.get_current_stream().record())
        with self._capture, cp.cuda.using_allocator(self._pool.malloc):
            # Compile kernels and populate this stream's private pool once.
            apply(self._input)
            self._capture.synchronize()
            self._capture.begin_capture()
            try:
                self._output = apply(self._input)
            finally:
                self._graph = self._capture.end_capture()

    def solve(self, rhs: cp.ndarray) -> cp.ndarray:
        # Reserve the output before launching any work that depends on the pool.
        result = cp.empty_like(self._output, order='F')
        self._input[...] = rhs
        self._graph.launch(cp.cuda.get_current_stream())
        # Previous stage loads and refinement solutions must survive later replays.
        result[...] = self._output
        return result


class BatchExecution:
    """Order access to shared buffers across sequential calls on different streams."""

    def __init__(self) -> None:
        self._graph: _PairGraph | None = None
        self._stream = cp.cuda.get_current_stream()
        self._ready = cp.cuda.Event(disable_timing=True)
        self._ready.record()

    def __enter__(self) -> None:
        stream = cp.cuda.get_current_stream()
        if stream.ptr != self._stream.ptr:
            stream.wait_event(self._ready)
            self._stream = stream

    def __exit__(self, *exc: object) -> None:
        # Even a failed solve may already have enqueued work using the pool.
        self.record_ready()

    def record_ready(self) -> None:
        self._ready.record()

    @property
    def captured(self) -> bool:
        return self._graph is not None

    def run(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray) -> cp.ndarray:
        """Replay the two-column SAV batch. Other batch sizes run the same operations eagerly."""
        if rhs.shape[1] != 2:
            return apply(rhs)
        return self.replay(apply, rhs)

    def replay(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray) -> cp.ndarray:
        if self._graph is None:
            self._graph = _PairGraph(apply, rhs)
        return self._graph.solve(rhs)

    def close(self) -> None:
        self._ready.synchronize()
        self._graph = None


class FluxExecution:
    """One fixed-shape field operation with a private cuBLAS workspace."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._blas = BatchBLAS()
        self._execution = BatchExecution()
        self._device = cp.cuda.Device().id
        self._closed = False

    def matmul(self, a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
        """A 2D product using the capture stream's handle, including transpose views."""
        if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]
                or a.dtype != cp.float64 or b.dtype != cp.float64):
            raise ValueError('Expected compatible FP64 flux matrices')
        ta, tb = a.flags.f_contiguous, b.flags.f_contiguous
        left = cp.ascontiguousarray(a.T if ta else a)
        right = cp.ascontiguousarray(b.T if tb else b)
        out = self._blas.product(left[None, None], right[None, None], transpose_a=ta, transpose_b=tb)
        return out[0, 0]

    def record_ready(self) -> None:
        """Include fixed boundary uploads in the first cross-stream wait."""
        self._execution.record_ready()

    def run_packed(self, apply: Callable[[cp.ndarray], cp.ndarray], value: cp.ndarray) -> cp.ndarray:
        """Capture one operation per instance. Its input and result have fixed layouts."""
        if self._closed:
            raise RuntimeError('The flux workspace was closed')
        if (value.shape != (self._size,) or value.dtype != cp.float64
                or value.device.id != self._device or cp.cuda.Device().id != self._device):
            raise ValueError('Expected a packed FP64 field on the active model device')

        def compute(fields: cp.ndarray) -> cp.ndarray:
            self._blas.bind()
            return apply(fields)

        with self._execution:
            return self._execution.replay(compute, value)

    def run(self, assemble: Callable[[cp.ndarray], tuple[cp.ndarray, cp.ndarray | float]],
            velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        def packed(value: cp.ndarray) -> cp.ndarray:
            load, work = assemble(value)
            # A fixed wall contributes a device scalar. Copy it out with its
            # load so the next stage cannot overwrite either result.
            return cp.concatenate((load, work.reshape(1))) if isinstance(work, cp.ndarray) else load

        result = self.run_packed(packed, velocity)
        if result.size == self._size:
            return result, 0.
        return result[:-1], result[-1:].reshape(())

    def close(self) -> None:
        if not self._closed:
            self._execution.close()
            self._blas.close()
            self._closed = True
