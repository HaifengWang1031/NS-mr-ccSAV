"""Fused FP64 wall lift and free-slip projection in MAC spectral variables."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

if TYPE_CHECKING:
    from solver.mac.grid import MACGrid

_THREADS = 128
_RECOVER = cp.RawKernel(r'''
extern "C" __global__ void recover_stokes_modes(
    double* fu, double* fv, const double* weight, const double* edge,
    const double* px, const double* py, const double* sx, const double* sy,
    const double* dx2, const double* dy2, double* pressure, double viscosity,
    int nx, int ny, int tiles_per_row,
    long long ub, long long uy, long long ux,
    long long vb, long long vy, long long vx, long long wy, long long wx
) {
    const int row = blockIdx.x / tiles_per_row;
    const int i = (blockIdx.x % tiles_per_row) * blockDim.x + threadIdx.x;
    if (i >= nx) return;
    const int col = row / ny, j = row % ny;
    const int mx = nx - 1, my = ny - 1;
    const double* reflected = edge ? edge + col * (2LL * mx + 2LL * my) : nullptr;
    constexpr double ref = 0.70710678118654752440; // sqrt(0.5)

    // The constant pressure mode fixes the zero-mean gauge.
    // A pressure mode owns its matching face modes; no other thread reads or
    // writes those force entries, so the projection can replace them in place.
    double *u_mode = nullptr, *v_mode = nullptr;
    double u = 0., v = 0., dx = 0., dy = 0., p = 0.;
    if (i > 0) {
        u_mode = fu + col * ub + j * uy + (i - 1) * ux;
        u = *u_mode;
        if (reflected) {
            const double um = reflected[i - 1], up = reflected[mx + i - 1];
            const double zu0 = ref * (up + um), zu1 = ref * (up - um);
            u -= viscosity * (py[j] * zu0 + py[ny + j] * zu1);
        }
        dx = sx[i - 1];
        p = -dx * u;
    }
    if (j > 0) {
        v_mode = fv + col * vb + (j - 1) * vy + i * vx;
        v = *v_mode;
        if (reflected) {
            const double* v_edges = reflected + 2LL * mx;
            const double vm = v_edges[j - 1], vp = v_edges[my + j - 1];
            const double zv0 = ref * (vp + vm), zv1 = ref * (vp - vm);
            v -= viscosity * (px[i] * zv0 + px[nx + i] * zv1);
        }
        dy = sy[j - 1];
        // Match the incumbent's separate multiplications and subtraction.
        p = __dsub_rn(p, dy * v);
    }
    // The two 1D spectra suffice; do not retain a dense inverse Poisson field.
    const double inv_laplace = (i || j) ? __ddiv_rn(1., dx2[i] + dy2[j]) : 0.;
    pressure[static_cast<long long>(row) * nx + i] = p * inv_laplace;

    if (i > 0 && j > 0) {
        const double curl = (dy * u - dx * v) * weight[(j - 1) * wy + (i - 1) * wx];
        *u_mode = dy * curl;
        *v_mode = -dx * curl;
    } else {
        if (i > 0) *u_mode = 0.;
        if (j > 0) *v_mode = 0.;
    }
}
''', 'recover_stokes_modes')


class FusedRecovery:
    """Recover MAC velocity in place and return pressure modes in one launch.

    All arrays are CuPy FP64. Coefficients px (2, nx), py (2, ny),
    sx (1, 1, nx-1), sy (1, ny-1, 1), dx2 (nx,), dy2 (ny,), and any edge array
    (cols, 2*(nx+ny-2)) must be C-contiguous. Each edge row is ordered
    u_minus, u_plus, v_minus, v_plus. Use edge=None for zero viscosity.
    Force spectra must be writable and not alias other inputs or themselves;
    they and weight (ny-1, nx-1) may have arbitrary element strides.
    """

    def __init__(self, grid: MACGrid, px: cp.ndarray, py: cp.ndarray, sx: cp.ndarray,
                 sy: cp.ndarray, dx2: cp.ndarray, dy2: cp.ndarray) -> None:
        self._nx, self._ny = grid.nx, grid.ny
        self._tiles_per_row = (grid.nx + _THREADS - 1) // _THREADS
        self._geometry = np.int32(grid.nx), np.int32(grid.ny), np.int32(self._tiles_per_row)
        self._coefficients = px, py, sx, sy, dx2, dy2

    def recover(self, fu: cp.ndarray, fv: cp.ndarray, weight: cp.ndarray,
                edge: cp.ndarray | None, viscosity: float) -> cp.ndarray:
        cols = fu.shape[0]
        pressure = cp.empty((cols, self._ny, self._nx), dtype=cp.float64)
        strides = tuple(np.int64(s // 8) for s in (*fu.strides, *fv.strides, *weight.strides))
        _RECOVER(
            (cols * self._ny * self._tiles_per_row,), (_THREADS,),
            (fu, fv, weight, edge if edge is not None else np.uint64(0),
             *self._coefficients, pressure, np.float64(viscosity), *self._geometry, *strides),
        )
        return pressure
