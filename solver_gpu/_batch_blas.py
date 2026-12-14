"""Private FP64 cuBLAS products and boundary solves for captured and eager operations."""
from __future__ import annotations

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

    def matmul(self, a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
        """A 2D product using the capture stream's handle, including transpose views."""
        if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]
                or a.dtype != cp.float64 or b.dtype != cp.float64):
            raise ValueError('Expected compatible FP64 matrices')
        ta, tb = a.flags.f_contiguous, b.flags.f_contiguous
        left = cp.ascontiguousarray(a.T if ta else a)
        right = cp.ascontiguousarray(b.T if tb else b)
        out = self.product(left[None, None], right[None, None], transpose_a=ta, transpose_b=tb)
        return out[0, 0]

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
