"""FP64 no-slip MAC Stokes solve with spectral fields and wall PCG on CUDA."""
from __future__ import annotations

from math import isfinite, sqrt
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from ._recovery import FusedRecovery
from ._transforms import FastRealTransforms

if TYPE_CHECKING:
    from solver.mac._transforms import TensorAxes
    from solver.mac.grid import MACGrid

_U_AXES: TensorAxes = ('dct2', 'dst1')
_V_AXES: TensorAxes = ('dst1', 'dct2')
_P_AXES: TensorAxes = ('dct2', 'dct2')
_RTOL_SQUARED = 1e-12**2
_MAX_ITERATIONS = 100
_THREADS = 128

_PRODUCT_SUM = cp.ReductionKernel(
    'float64 x, float64 y', 'float64 out', 'x * y', 'a + b', 'out = a', '0',
    'wall_product_sum',
)
_CROSS = cp.ElementwiseKernel(
    'float64 w, float64 cy, float64 cx, float64 scale', 'float64 out',
    'out = scale * w * cy * cx', 'wall_cross_coefficients',
)
_WEIGHT = cp.ElementwiseKernel(
    'float64 dy, float64 dx, float64 mass, float64 viscosity', 'float64 out',
    'const double lam = dy + dx; out = 1. / (lam * (mass + viscosity * lam))', 'wall_shift_weight',
)
_TRACE = cp.ReductionKernel(
    'float64 sy, float64 u, float64 sx, float64 v, float64 w, float64 c',
    'float64 out', 'c * ((sy * u - sx * v) * w)', 'a + b', 'out = a', '0',
    'wall_reflected_trace',
)

_KERNELS = cp.RawModule(code=r'''
// One block handles the two reflected outputs for a mode and both RHS.
extern "C" __global__ void wall_action(
    const double* b, const double* bt, const double* diag,
    const double* in, double* out, int mx, int my, int active
) {
    const int t = threadIdx.x, lane = t & 31, row = blockIdx.x;
    const bool u = row < mx;
    const int mode = u ? row : row - mx;
    const int own = u ? mx : my, other = u ? my : mx;
    const int width = 2 * (mx + my);
    const int source = (u ? 2 * mx : 0) + (mode & 1) * other;
    const double* weights = (u ? bt : b) + mode * other;
    double a = 0., c = 0.;
    for (int k = t; k < other; k += blockDim.x) {
        const double w = weights[k];
        if (active & 1) a += w * in[source + k];
        if (active & 2) c += w * in[width + source + k];
    }
    // Odd and even sine modes contribute to distinct reflected outputs.
    for (int s = 16; s >= 2; s >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, s);
        c += __shfl_down_sync(0xffffffffu, c, s);
    }
    extern __shared__ double shared[];
    const int parts = blockDim.x / 16;
    if (lane < 2) {
        const int i = 2 * (t >> 5) + lane;
        shared[i] = a;
        shared[parts + i] = c;
    }
    __syncthreads();
    if (t < 2) {
        a = 0.; c = 0.;
        for (int i = t; i < parts; i += 2) {
            a += shared[i];
            c += shared[parts + i];
        }
        const int dest = (u ? 0 : 2 * mx) + t * own + mode;
        if (active & 1) out[dest] = a + diag[dest] * in[dest];
        if (active & 2) out[width + dest] = c + diag[dest] * in[width + dest];
    }
}

// Only thread zero consumes the block sum. Synchronize before reusing its scratch.
__device__ double block_sum(double value, double* partial) {
    const int t = threadIdx.x;
    for (int s = 16; s > 0; s >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, s);
    if ((t & 31) == 0) partial[t >> 5] = value;
    __syncthreads();
    if (t == 0)
        for (int w = 1; w < blockDim.x / 32; ++w) value += partial[w];
    __syncthreads();
    return value;
}

extern "C" __global__ void cg_reset(
    const double* b, const double* ax, const double* inv_diag,
    double* x, double* r, double* p, double* rho, double* norm2, double* cutoff,
    int width, int active, int restart, double rtol2
) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (!(active & (1 << row))) return;
    const int offset = row * width;
    double rr = 0., rz = 0.;
    for (int i = t; i < width; i += blockDim.x) {
        const int k = offset + i;
        const double v = restart ? b[k] - ax[k] : b[k];
        if (!restart) x[k] = 0.;
        r[k] = v;
        p[k] = v * inv_diag[i];
        rr += v * v;
        rz += v * p[k];
    }
    extern __shared__ double shared[];
    rr = block_sum(rr, shared);
    rz = block_sum(rz, shared);
    if (t == 0) {
        rho[row] = rz;
        norm2[row] = rr;
        if (!restart) cutoff[row] = rr * rtol2;
    }
}

extern "C" __global__ void cg_step(
    const double* ap, const double* inv_diag, const double* cutoff,
    double* x, double* r, double* p, double* rho, double* norm2,
    int width, int active
) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (!(active & (1 << row))) return;
    const int offset = row * width;
    extern __shared__ double shared[];
    __shared__ double coefficient;
    double pap = 0.;
    for (int i = t; i < width; i += blockDim.x) {
        const int k = offset + i;
        pap += p[k] * ap[k];
    }
    pap = block_sum(pap, shared);
    if (t == 0)
        coefficient = (pap > 0. && isfinite(pap)) ? rho[row] / pap : -1.;
    __syncthreads();
    const double alpha = coefficient;
    if (alpha < 0.) {
        if (t == 0) norm2[row] = -1.;
        return;
    }
    double rr = 0., rz = 0.;
    for (int i = t; i < width; i += blockDim.x) {
        const int k = offset + i;
        x[k] += alpha * p[k];
        const double v = r[k] - alpha * ap[k];
        r[k] = v;
        rr += v * v;
        rz += v * (v * inv_diag[i]);
    }
    rr = block_sum(rr, shared);
    rz = block_sum(rz, shared);
    if (t == 0) {
        norm2[row] = rr;
        coefficient = rr <= cutoff[row] ? -1. : rz / rho[row];
        rho[row] = rz;
    }
    __syncthreads();
    const double beta = coefficient;
    if (beta >= 0.) {
        for (int i = t; i < width; i += blockDim.x) {
            const int k = offset + i;
            p[k] = r[k] * inv_diag[i] + beta * p[k];
        }
    }
}
''')


def _axis(n: int, h: float) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    modes = cp.arange(n, dtype=cp.float64)
    half = (cp.pi / (2*n)) * modes
    first = sqrt(2/n) * cp.cos(half)
    first[0] = 1/sqrt(n)
    pressure_edges = cp.stack((first, first * (1. - 2.*(modes % 2))))
    # Square-root Laplacian eigenvalues, evaluated without cancellation.
    derivative = (2/h) * cp.sin(half[1:])
    return pressure_edges, derivative, first[1:]*derivative


def _converged_rows(mask: int, residuals: np.ndarray, targets: np.ndarray) -> int:
    """Return the active rows whose squared residual has reached its target."""
    found = 0
    for row, value in enumerate(residuals):
        bit = 1 << row
        if not mask & bit:
            continue
        if not (isfinite(value) and value >= 0.):
            raise RuntimeError('Non-finite residual or breakdown in wall Stokes PCG')
        if value <= targets[row]:
            found |= bit
    return found


class WallStokes:
    """Batched free-slip diagonalization with exact no-slip wall correction.

    Edge vectors are stored in the orthonormal (minus, plus) reflection basis
    for each direction. Each parallel-wall block is then diagonal, and all
    four perpendicular couplings use one matrix and its transpose.
    """

    def __init__(self, grid: MACGrid) -> None:
        self.grid = grid
        self._mx, self._my = np.int32(grid.nx-1), np.int32(grid.ny-1)
        self._modes = int(self._mx + self._my)
        self._px, sx, self._cx = _axis(grid.nx, grid.hx)
        self._py, sy, self._cy = _axis(grid.ny, grid.hy)
        self._sx = sx[None, None, :]
        self._tx = -sqrt(2.)*self._cx[None, None, :]
        self._ty = sqrt(2.)*self._cy[None, :, None]
        self._sy = sy[None, :, None]
        self._cx2 = self._cx**2
        self._cy2 = self._cy**2
        dx, dy = cp.zeros(grid.nx), cp.zeros(grid.ny)
        dx[1:] = sx**2
        dy[1:] = sy**2
        self._dy, self._dx = dy[1:, None], dx[None, 1:]
        self._weight = cp.empty((grid.ny-1, grid.nx-1), dtype=cp.float64)
        self._transforms = FastRealTransforms()
        self._recovery = FusedRecovery(grid, self._px, self._py, self._sx, self._sy, dx, dy)
        self._shift: tuple[float, float] | None = None
        self._cross: cp.ndarray | None = None
        self._cross_t: cp.ndarray | None = None
        self._wall_kernel = _KERNELS.get_function('wall_action')
        self._reset_kernel = _KERNELS.get_function('cg_reset')
        self._step_kernel = _KERNELS.get_function('cg_step')

    def _prepare_shift(self, mass: float, viscosity: float) -> None:
        key = (mass, viscosity)
        if key == self._shift:
            return
        _WEIGHT(self._dy, self._dx, mass, viscosity, self._weight)
        if viscosity > 0.:
            g = self.grid
            w = self._weight
            scale = 2*viscosity
            # In the reflected basis, the minus (plus) diagonal receives only
            # odd (even) perpendicular modes. The wall penalty is unchanged.
            uy = g.hy**2/2
            vx = g.hx**2/2
            self._diag = cp.concatenate((
                uy + scale*_PRODUCT_SUM(w[::2, :], self._cy2[::2, None], axis=0),
                uy + scale*_PRODUCT_SUM(w[1::2, :], self._cy2[1::2, None], axis=0),
                vx + scale*_PRODUCT_SUM(w[:, ::2], self._cx2[None, ::2], axis=1),
                vx + scale*_PRODUCT_SUM(w[:, 1::2], self._cx2[None, 1::2], axis=1),
            ))
            self._inv_diag = cp.reciprocal(self._diag)
            if self._cross is None:
                self._cross = cp.empty_like(w)
                self._cross_t = cp.empty((self._mx, self._my), dtype=cp.float64)
            _CROSS(w, self._cy[:, None], self._cx[None, :], -scale, self._cross)
            cp.copyto(self._cross_t, self._cross.T)
        self._shift = key

    def _action(self, vector: cp.ndarray, out: cp.ndarray, active: int) -> None:
        self._wall_kernel(
            (self._modes,), (_THREADS,),
            (self._cross, self._cross_t, self._diag, vector, out,
             self._mx, self._my, np.int32(active)),
            shared_mem=2*(_THREADS//16)*8,
        )

    def _pcg(self, rhs: cp.ndarray, x: cp.ndarray) -> int:
        """Independent PCG recurrences in one or two contiguous RHS rows."""
        cols, width = rhs.shape
        width = np.int32(width)
        blocks, threads = (cols,), (_THREADS,)
        shared = (_THREADS//32)*8
        r, p, ap = (cp.empty_like(rhs) for _ in range(3))
        rho, norm2, cutoff = (cp.empty(cols, dtype=cp.float64) for _ in range(3))

        def reset(mask: int, restart: bool) -> None:
            self._reset_kernel(
                blocks, threads, (rhs, ap, self._inv_diag, x, r, p, rho, norm2,
                                  cutoff, width, np.int32(mask), np.int32(restart),
                                  _RTOL_SQUARED), shared_mem=shared,
            )

        active = (1 << cols) - 1
        reset(active, restart=False)
        start = norm2.get()
        if any(not isfinite(value) for value in start):
            raise RuntimeError('Non-finite wall Stokes RHS')
        targets = _RTOL_SQUARED * start
        for row, value in enumerate(start):
            if value == 0.:
                active &= ~(1 << row)
        count = 0
        for iteration in range(1, _MAX_ITERATIONS+1):
            if not active:
                return count
            count += active.bit_count()
            self._action(p, ap, active)
            self._step_kernel(
                blocks, threads, (ap, self._inv_diag, cutoff, x, r, p, rho, norm2,
                                  width, np.int32(active)), shared_mem=shared,
            )
            candidates = active if iteration == _MAX_ITERATIONS else _converged_rows(active, norm2.get(), targets)
            if candidates:
                # Accept on b-Ax, not only the recursively updated residual.
                # Restart any false candidate from b-Ax. At the cap check
                # every row in case recurrence error hid true convergence.
                self._action(x, ap, candidates)
                reset(candidates, restart=True)
                active &= ~_converged_rows(candidates, norm2.get(), targets)
        if active:
            raise RuntimeError(f'Wall Stokes PCG did not converge in {_MAX_ITERATIONS} iterations')
        return count

    def solve(
        self, rhs_batch: cp.ndarray, *, mass: float, viscosity: float,
    ) -> tuple[cp.ndarray, cp.ndarray, int]:
        """Return packed velocity, zero-mean cell pressures and the sum of wall iterations."""
        if not (isfinite(mass) and isfinite(viscosity)) or min(mass, viscosity) < 0 or mass+viscosity <= 0:
            raise ValueError('Require mass,viscosity >= 0 and nonzero total')
        g = self.grid
        if (not isinstance(rhs_batch, cp.ndarray) or rhs_batch.dtype != cp.float64
                or rhs_batch.ndim != 2 or rhs_batch.shape[1] != g.size or rhs_batch.shape[0] == 0):
            raise ValueError('Require a CuPy FP64 RHS with shape (cols, grid.size)')
        self._prepare_shift(mass, viscosity)
        cols = rhs_batch.shape[0]
        velocity = cp.empty((cols, g.size), dtype=cp.float64)
        fu = velocity[:, :g.nu].reshape(cols, g.ny, g.nx-1)
        fv = velocity[:, g.nu:].reshape(cols, g.ny-1, g.nx)
        self._transforms.transform(rhs_batch[:, :g.nu].reshape(fu.shape), _U_AXES, inverse=False, out=fu)
        self._transforms.transform(rhs_batch[:, g.nu:].reshape(fv.shape), _V_AXES, inverse=False, out=fv)
        count = 0
        edge = None
        if viscosity > 0.:
            # Reflection selects odd or even modes. Fuse each parity's
            # weighted curl and wall contraction without a dense curl field.
            u, v, w = fu[:, 1:, :], fv[:, :, 1:], self._weight
            trace = cp.concatenate((
                _TRACE(self._sy[:, ::2], u[:, ::2], self._sx, v[:, ::2],
                       w[::2], self._ty[:, ::2], axis=1),
                _TRACE(self._sy[:, 1::2], u[:, 1::2], self._sx, v[:, 1::2],
                       w[1::2], self._ty[:, 1::2], axis=1),
                _TRACE(self._sy, u[:, :, ::2], self._sx[:, :, ::2], v[:, :, ::2],
                       w[:, ::2], self._tx[:, :, ::2], axis=2),
                _TRACE(self._sy, u[:, :, 1::2], self._sx[:, :, 1::2], v[:, :, 1::2],
                       w[:, 1::2], self._tx[:, :, 1::2], axis=2),
            ), axis=1)
            edge = cp.empty_like(trace)
            for start in range(0, cols, 2):
                count += self._pcg(trace[start:start+2], edge[start:start+2])
        pressure_modes = self._recovery.recover(fu, fv, self._weight, edge, viscosity)
        self._transforms.transform(fu, _U_AXES, inverse=True, out=fu)
        self._transforms.transform(fv, _V_AXES, inverse=True, out=fv)
        pressure = self._transforms.transform(pressure_modes, _P_AXES, inverse=True, out=pressure_modes)
        return velocity, pressure, count
