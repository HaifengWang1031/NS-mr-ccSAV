"""Orthonormal FP64 tensor transforms with real cuFFT batches and fused CUDA packing."""
from __future__ import annotations

from math import pi, sqrt
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
from cupyx.scipy.fft import irfft

if TYPE_CHECKING:
    from solver.mac._transforms import TensorAxes

_ROWS = 0
_TRANSPOSE_IN = 1
_TRANSPOSE_OUT = 2
_TILE = 32
_TILE_THREADS = 8
# Bound each FFT operand, not the sum of all solver allocations.
_MAX_FFT_BYTES = 64 << 20

_MOVES = cp.RawModule(code=r'''
// A move can gather related entries into one value, then scatter it. Along y,
// the intervening shared-memory tile keeps both sides of the transpose coalesced.
struct DctPack {
    using In = double;
    using Out = double;
    using Value = double;
    __device__ static Value load(const In* x, long long stride, int k, int n,
                                 const double2*, double) {
        const int j = k < (n+1)/2 ? 2*k : 2*(n-k)-1;
        return x[j*stride];
    }
    __device__ static void store(Out* y, long long stride, int k, int, Value x) {
        y[k*stride] = x;
    }
};

struct DctExtract {
    using In = double2;
    using Out = double;
    using Value = double2;
    __device__ static Value load(const In* x, long long stride, int k, int,
                                 const double2* phase, double scale) {
        const double2 z = x[k*stride];
        if (k == 0) return make_double2(z.x * (scale * 0.7071067811865475244), 0.);
        const double2 p = phase[k];
        // C[k] and C[n-k] from one Hermitian bin.
        return make_double2(scale * (z.x*p.x + z.y*p.y), scale * (z.x*p.y - z.y*p.x));
    }
    __device__ static void store(Out* y, long long stride, int k, int n, Value c) {
        y[k*stride] = c.x;
        if (k != 0 && k < n-k) y[(n-k)*stride] = c.y;
    }
};

struct IdctPack {
    using In = double;
    using Out = double2;
    using Value = double2;
    __device__ static Value load(const In* x, long long stride, int k, int n,
                                 const double2* phase, double scale) {
        const double a = x[k*stride];
        if (k == 0 || k == n-k) return make_double2(a * (scale * 1.4142135623730950488), 0.);
        const double b = x[(n-k)*stride];
        const double2 p = phase[k];
        return make_double2(scale * (a*p.x + b*p.y), scale * (a*p.y - b*p.x));
    }
    __device__ static void store(Out* y, long long stride, int k, int, Value z) {
        y[k*stride] = z;
    }
};

struct IdctExtract {
    using In = double;
    using Out = double;
    using Value = double;
    __device__ static Value load(const In* x, long long stride, int k, int n,
                                 const double2*, double scale) {
        const int j = k % 2 ? n-1-k/2 : k/2;
        return scale * x[j*stride];
    }
    __device__ static void store(Out* y, long long stride, int k, int, Value x) {
        y[k*stride] = x;
    }
};

struct DstPack {
    using In = double;
    using Out = double;
    using Value = double;
    __device__ static Value load(const In* x, long long stride, int k, int n,
                                 const double2*, double) {
        return k == 0 || k == n+1 ? 0. : x[(k-1)*stride];
    }
    __device__ static void store(Out* y, long long stride, int k, int n, Value x) {
        y[k*stride] = x;
        if (k != 0 && k != n+1) y[(2*(n+1)-k)*stride] = -x;
    }
};

struct DstExtract {
    using In = double2;
    using Out = double;
    using Value = double;
    __device__ static Value load(const In* x, long long stride, int k, int,
                                 const double2*, double scale) {
        return scale * x[(k+1)*stride].y;
    }
    __device__ static void store(Out* y, long long stride, int k, int, Value x) {
        y[k*stride] = x;
    }
};

template<class Op, int layout, int tile_size, int tile_threads>
__global__ void move_rows(const typename Op::In* src, typename Op::Out* dst,
                          const double2* phase, int n, int rows, int width, int out_width,
                          long long batch_stride, long long row_stride, long long input_stride,
                          long long dst_batch_stride, int first_row, int dst_rows,
                          double scale, int grid_x, int grid_y) {
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int block_x = blockIdx.x % grid_x;
    const int strip = blockIdx.x / grid_x;
    const int block_y = strip % grid_y;
    const long long batch = strip / grid_y;
    const auto* x = src + batch*batch_stride;
    auto* y = dst + batch*dst_batch_stride;
    if (layout == 0) {
        const int row = block_y*tile_threads + ty;
        const int k = block_x*tile_size + tx;
        if (row < rows && k < width) {
            const auto v = Op::load(x + row*row_stride, input_stride, k, n, phase, scale);
            Op::store(y + (long long)(first_row + row)*out_width, 1, k, n, v);
        }
        return;
    }

    __shared__ typename Op::Value tile[tile_size][tile_size+1];
    const int bx = block_x*tile_size, by = block_y*tile_size;
    #pragma unroll
    for (int j = 0; j < tile_size; j += tile_threads) {
        const int row = layout == 1 ? bx+tx : by+ty+j;
        const int k = layout == 1 ? by+ty+j : bx+tx;
        if (row < rows && k < width)
            tile[ty+j][tx] = Op::load(x + row*row_stride, input_stride, k, n, phase, scale);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < tile_size; j += tile_threads) {
        const int row = layout == 1 ? bx+ty+j : by+tx;
        const int k = layout == 1 ? by+tx : bx+ty+j;
        if (row < rows && k < width) {
            const long long offset = layout == 1 ? (long long)row*out_width : first_row + row;
            Op::store(y + offset, layout == 1 ? 1 : dst_rows, k, n, tile[tx][ty+j]);
        }
    }
}
''', name_expressions=tuple(
    f'move_rows<{op}, {layout}, {_TILE}, {_TILE_THREADS}>'
    for pack, extract in (('DctPack', 'DctExtract'), ('IdctPack', 'IdctExtract'),
                          ('DstPack', 'DstExtract'))
    for op, layout in ((pack, _ROWS), (pack, _TRANSPOSE_IN),
                       (extract, _ROWS), (extract, _TRANSPOSE_OUT))
))


def _move(src: cp.ndarray, op: str, layout: int, n: int, width: int, out_width: int,
          *, phase: cp.ndarray | None = None, scale: float = 1.,
          out: cp.ndarray | None = None, first_row: int = 0) -> cp.ndarray:
    batch = src.shape[0]
    row_axis = 2 if layout == _TRANSPOSE_IN else 1
    rows = src.shape[row_axis]
    dst_rows = rows if out is None else out.shape[2 if layout == _TRANSPOSE_OUT else 1]
    if out is None:
        shape = (batch, out_width, rows) if layout == _TRANSPOSE_OUT else (batch, rows, out_width)
        out = cp.empty(shape, dtype=cp.complex128 if op == 'IdctPack' else cp.float64)
    strides = tuple(np.int64(src.strides[a] // src.itemsize) for a in (0, row_axis, 3-row_axis))
    x, y = (rows, width) if layout == _TRANSPOSE_IN else (width, rows)
    tile_y = _TILE_THREADS if layout == _ROWS else _TILE
    grid_x, grid_y = (x+_TILE-1)//_TILE, (y+tile_y-1)//tile_y
    _MOVES.get_function(f'move_rows<{op}, {layout}, {_TILE}, {_TILE_THREADS}>')(
        (batch*grid_x*grid_y,), (_TILE, _TILE_THREADS),
        (src, out, src if phase is None else phase, np.int32(n), np.int32(rows),
         np.int32(width), np.int32(out_width), *strides, np.int64(out.strides[0] // out.itemsize),
         np.int32(first_row), np.int32(dst_rows), np.float64(scale), np.int32(grid_x), np.int32(grid_y)),
    )
    return out


class FastRealTransforms:
    """Batched DCT-II / DST-I on the y and x axes of a CuPy FP64 field."""

    def __init__(self) -> None:
        self._phases: dict[tuple[int, int], cp.ndarray] = {}

    def _phase(self, n: int, device: int) -> cp.ndarray:
        key = device, n
        if key not in self._phases:
            modes = cp.arange(n//2+1, dtype=cp.float64)
            self._phases[key] = cp.exp((1j*pi/(2*n)) * modes)
        return self._phases[key]

    def _axis(self, values: cp.ndarray, axis: int, kind: str, inverse: bool,
              out: cp.ndarray | None) -> cp.ndarray:
        n = values.shape[axis]
        pack, extract = (_TRANSPOSE_IN, _TRANSPOSE_OUT) if axis == 1 else (_ROWS, _ROWS)
        batch, rows = values.shape[0], values.shape[3-axis]
        if kind == 'dst1':
            extended = 2*(n+1)
            packed = extended+2

            def fft(src: cp.ndarray, out: cp.ndarray | None, start: int) -> cp.ndarray:
                work = _move(src, 'DstPack', pack, n, n+2, extended)
                work = cp.fft.rfft(work)
                return _move(work, 'DstExtract', extract, n, n, n, scale=-1/sqrt(extended),
                             out=out, first_row=start)
        elif kind == 'dct2':
            bins = n//2+1
            packed = 2*bins
            phase = self._phase(n, values.device.id)

            def fft(src: cp.ndarray, out: cp.ndarray | None, start: int) -> cp.ndarray:
                if inverse:
                    work = _move(src, 'IdctPack', pack, n, bins, bins, phase=phase, scale=sqrt(n/2))
                    # The disposable spectrum needn't be copied; normalize in extraction.
                    work = irfft(work, n=n, norm='forward', overwrite_x=True)
                    return _move(work, 'IdctExtract', extract, n, n, n, scale=1/n,
                                 out=out, first_row=start)
                work = _move(src, 'DctPack', pack, n, n, n)
                work = cp.fft.rfft(work)
                return _move(work, 'DctExtract', extract, n, bins, n, phase=phase, scale=sqrt(2/n),
                             out=out, first_row=start)
        else:
            raise ValueError(f'Unexpected transform: {kind}')

        capacity = max(1, _MAX_FFT_BYTES//(8*batch*packed))
        if rows <= capacity:
            return fft(values, out, 0)
        # Slabs write directly to the full output. Balance the rows per slab
        # to avoid extra plan sizes except for an uneven tail.
        chunks = (rows+capacity-1)//capacity
        slab = (rows+chunks-1)//chunks
        if out is None:
            out = cp.empty(values.shape, dtype=cp.float64)
        for first in range(0, rows, slab):
            end = first+slab
            src = values[:, :, first:end] if axis == 1 else values[:, first:end, :]
            fft(src, out, first)
        return out

    def transform(self, values: cp.ndarray, kinds: TensorAxes, *, inverse: bool,
                  out: cp.ndarray | None = None) -> cp.ndarray:
        """Write both axes into one destination, which may be the source."""
        # Each extraction writes only the rows already packed on this stream.
        if min(values.shape[1:]) < 1:
            raise ValueError('Transform axes must have positive lengths')
        if values.shape[0] == 0:
            return cp.empty(values.shape, dtype=cp.float64)
        values = self._axis(values, 1, kinds[0], inverse, out)
        return self._axis(values, 2, kinds[1], inverse, values)
