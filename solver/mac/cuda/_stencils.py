"""FP64 physical stencils and diagnostics for homogeneous no-slip MAC."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

if TYPE_CHECKING:
    from solver.mac.grid import MACGrid


_THREADS = 256
_NULL = np.uint64(0)

_KERNELS = cp.RawModule(code=r'''
// Full-coordinate face access with the two normal boundary traces fixed to zero.
__device__ __forceinline__ double u_face(const double* u, int nx, int j, int i) {
    return (i == 0 || i == nx) ? 0.0 : u[j*(nx-1) + i-1];
}

__device__ __forceinline__ double v_face(const double* v, int nx, int ny, int j, int i) {
    return (j == 0 || j == ny) ? 0.0 : v[(j-1)*nx + i];
}

__device__ __forceinline__ double infinity() {
    return __longlong_as_double(0x7ff0000000000000LL);
}

__device__ __forceinline__ double magnitude(double x) {
    // fmax ignores NaNs, so map them to infinity before reducing.
    return isnan(x) ? infinity() : fabs(x);
}

template <int N, bool sum>
__device__ __forceinline__ void warp_reduce(double (&values)[N]) {
    for (int step = 16; step; step /= 2) {
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const double peer = __shfl_down_sync(0xffffffffu, values[k], step);
            values[k] = sum ? values[k] + peer : fmax(values[k], peer);
        }
    }
}

template <int N, bool sum>
__device__ __forceinline__ void block_reduce(double (&values)[N]) {
    __shared__ double partial[N][32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    warp_reduce<N, sum>(values);
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < N; ++k) partial[k][warp] = values[k];
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            values[k] = lane < blockDim.x / 32 ? partial[k][lane] : 0.0;
        }
        warp_reduce<N, sum>(values);
    }
}

extern "C" __global__ void convection_kernel(
    const double* u, double* out, int nx, int ny, int nu, int size, double hx, double hy
) {
    const double* v = u + nu;
    for (int k = blockIdx.x*blockDim.x + threadIdx.x; k < size; k += gridDim.x*blockDim.x) {
        const double a = u[k];
        double e, w, n, s;      // Convected field at the neighbouring faces.
        double ae, aw, an, as;  // Advecting field at the dual-cell boundaries.
        if (k < nu) {
            const int j = k/(nx-1), i = k%(nx-1) + 1;
            e = u_face(u, nx, j, i+1);
            w = u_face(u, nx, j, i-1);
            n = j+1 < ny ? u[k+nx-1] : -a;
            s = j > 0 ? u[k-nx+1] : -a;
            ae = 0.5*(a+e);
            aw = 0.5*(a+w);
            an = 0.5*(v_face(v, nx, ny, j+1, i-1) + v_face(v, nx, ny, j+1, i));
            as = 0.5*(v_face(v, nx, ny, j, i-1) + v_face(v, nx, ny, j, i));
        } else {
            const int j = (k-nu)/nx + 1, i = (k-nu)%nx;
            e = i+1 < nx ? u[k+1] : -a;
            w = i > 0 ? u[k-1] : -a;
            n = v_face(v, nx, ny, j+1, i);
            s = v_face(v, nx, ny, j-1, i);
            ae = 0.5*(u_face(u, nx, j-1, i+1) + u_face(u, nx, j, i+1));
            aw = 0.5*(u_face(u, nx, j-1, i) + u_face(u, nx, j, i));
            an = 0.5*(a+n);
            as = 0.5*(a+s);
        }
        // Conservative flux minus half the dual-cell divergence is skew off ker(D).
        const double flux_x = (ae*0.5*(a+e) - aw*0.5*(a+w))/hx;
        const double flux_y = (an*0.5*(a+n) - as*0.5*(a+s))/hy;
        out[k] = (flux_x+flux_y) - 0.5*a*((ae-aw)/hx + (an-as)/hy);
    }
}

extern "C" __global__ void check_parts(
    const double* velocity, const double* pressure, const double* rhs,
    const double* convection, const double* response, double* linear, double* parts,
    int nx, int ny, int nu, int size, double hx, double hy, double ax, double ay,
    double mass, double viscosity, double pressure_scale
) {
    const int col = blockIdx.y, cells = nx*ny;
    const double* u = velocity + col*size;
    const double* p = pressure ? pressure + col*cells : nullptr;
    const double alpha = response ? *response : 0.0;
    // Defect, RHS, convection, divergence, velocity, and nonfinite K or pressure.
    double values[6] = {};
    for (int k = blockIdx.x*blockDim.x + threadIdx.x;
         k < size+cells; k += gridDim.x*blockDim.x) {
        if (k < size) {
            const bool is_v = k >= nu;
            const int width = nx-1+is_v, height = ny-is_v;
            const int face = k-(is_v ? nu : 0), i = face%width, j = face/width;
            const int off = col*size+k;
            const double a = u[k];
            const bool wall_x = is_v && (i == 0 || i == width-1);
            const bool wall_y = !is_v && (j == 0 || j == height-1);
            double lap = ((2+wall_x)*ax + (2+wall_y)*ay)*a;
            if (i > 0) lap -= ax*u[k-1];
            if (i+1 < width) lap -= ax*u[k+1];
            if (j > 0) lap -= ay*u[k-width];
            if (j+1 < height) lap -= ay*u[k+width];
            if (linear) linear[off] = lap;
            if (p) {
                const double f = rhs[off];
                const int pk = j*nx+i;
                const double grad = (p[pk+(is_v ? nx : 1)] - p[pk])/(is_v ? hy : hx);
                double defect = mass*a;
                if (viscosity != 0.0) defect += viscosity*lap;
                defect = (defect + pressure_scale*grad) - f;
                if (convection) {
                    const double adv = convection[off];
                    defect += alpha*adv;
                    values[2] = fmax(values[2], magnitude(adv));
                }
                values[0] = fmax(values[0], magnitude(defect));
                values[1] = fmax(values[1], magnitude(f));
            }
            values[4] = fmax(values[4], magnitude(a));
            if (!isfinite(lap)) values[5] = 1.0;
        } else {
            const int pk = k-size, i = pk%nx, j = pk/nx;
            const double east = u_face(u, nx, j, i+1), west = u_face(u, nx, j, i);
            const double north = v_face(u+nu, nx, ny, j+1, i);
            const double south = v_face(u+nu, nx, ny, j, i);
            const double div = (east-west)/hx + (north-south)/hy;
            values[3] = fmax(values[3], magnitude(div));
            if (p && !isfinite(p[pk])) values[5] = 1.0;
        }
    }
    block_reduce<6, false>(values);
    if (threadIdx.x == 0) {
        const int stride = gridDim.x*gridDim.y, part = col*gridDim.x+blockIdx.x;
        for (int k = 0; k < 6; ++k) parts[k*stride+part] = values[k];
    }
}

extern "C" __global__ void finish_checks(
    const double* parts, int count, const double* response, double* metrics
) {
    double values[6] = {};
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        for (int k = 0; k < 6; ++k) values[k] = fmax(values[k], parts[k*count+j]);
    }
    block_reduce<6, false>(values);
    if (threadIdx.x == 0) {
        double denominator = 1.0 + values[1];
        if (response) denominator += fabs(*response)*values[2];
        const bool equation_ok = isfinite(values[0]) && isfinite(denominator);
        metrics[0] = equation_ok ? values[0]/denominator : infinity();
        metrics[1] = values[3];
        metrics[2] = values[4];
        metrics[3] = equation_ok && isfinite(values[3]) && isfinite(values[4]) && values[5] == 0.0;
    }
}

extern "C" __global__ void diagnostic_parts(
    const double* u, const double* linear, const double* force, double* parts,
    int nx, int ny, int nu, int size, double hx, double hy, double lx, double ly
) {
    // In the collocated angular moment, the two half contributions of each free
    // face have the same lever arm. The normal boundary faces contribute zero.
    double values[4] = {};
    for (int k = blockIdx.x*blockDim.x + threadIdx.x; k < size; k += gridDim.x*blockDim.x) {
        const double a = u[k];
        const double arm = k < nu ? 0.5*ly - (k/(nx-1)+0.5)*hy
                                  : ((k-nu)%nx+0.5)*hx - 0.5*lx;
        values[0] += a*a;
        values[1] += a*linear[k];
        values[2] += a*arm;
        values[3] += a*force[k];
    }
    block_reduce<4, true>(values);
    if (threadIdx.x == 0) {
        for (int k = 0; k < 4; ++k) parts[k*gridDim.x+blockIdx.x] = values[k];
    }
}

extern "C" __global__ void finish_diagnostics(
    const double* parts, int count, const double* r, const double* divergence,
    double area, double nu, double* out
) {
    double values[4] = {};
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        for (int k = 0; k < 4; ++k) values[k] += parts[k*count+j];
    }
    block_reduce<4, true>(values);
    if (threadIdx.x == 0) {
        const double kinetic = 0.5*(area*values[0]);
        const double h1 = area*values[1], aux = *r, delta = aux-1.0;
        out[0] = kinetic;
        out[1] = kinetic + 0.5*(delta*delta);
        out[2] = *divergence;
        out[3] = h1;
        out[4] = aux;
        out[5] = area*values[2];
        out[6] = area*values[3];
        out[7] = nu*h1;
    }
}
''', options=('--fmad=false',))


def _blocks(count: int) -> int:
    return min(1024, (count + _THREADS - 1)//_THREADS)


class MACStencils:
    """Operate on contiguous CuPy FP64 packed face vectors and cell pressures."""

    DIAGNOSTIC_KEYS = (
        'kinetic', 'modified_energy', 'divergence_inf', 'h1_seminorm_squared',
        'r', 'angular_momentum', 'power', 'dissipation',
    )

    def __init__(self, grid: MACGrid, nu: float) -> None:
        self.grid = grid
        self.nu = np.float64(nu)
        self._geometry = (
            np.int32(grid.nx), np.int32(grid.ny), np.int32(grid.nu), np.int32(grid.size),
            np.float64(grid.hx), np.float64(grid.hy),
        )
        self._lap_weights = np.float64(1/grid.hx**2), np.float64(1/grid.hy**2)
        self._lengths = np.float64(grid.lx), np.float64(grid.ly)
        self._area = np.float64(grid.area)
        self._convection = _KERNELS.get_function('convection_kernel')
        self._check_parts = _KERNELS.get_function('check_parts')
        self._finish_checks = _KERNELS.get_function('finish_checks')
        self._diagnostic_parts = _KERNELS.get_function('diagnostic_parts')
        self._finish_diagnostics = _KERNELS.get_function('finish_diagnostics')

    def nonlinear(self, velocity: cp.ndarray) -> cp.ndarray:
        result = cp.empty_like(velocity)
        self._convection((_blocks(self.grid.size),), (_THREADS,), (velocity, result, *self._geometry))
        return result

    def equation_checks(
        self, velocity: cp.ndarray, pressure: cp.ndarray | None, rhs: cp.ndarray | None, *, mass: float,
        viscosity: float, pressure_scale: float = 1., convection: cp.ndarray | None = None,
        response: cp.ndarray | None = None, keep_linear: bool = True,
    ) -> tuple[cp.ndarray | None, cp.ndarray]:
        """Check every face and pressure cell in each contiguous input row.

        Return optional K velocity and the batch maxima of relative momentum
        defect, absolute divergence and velocity magnitude, plus a finite flag.
        Convection and device-scalar response are supplied together for a SAV stage.
        With neither pressure nor RHS, compute only the spatial diagnostics.
        """
        assert (pressure is None) == (rhs is None)
        cols = velocity.shape[0]
        blocks = _blocks(self.grid.size + self.grid.np)
        count = cols*blocks
        linear = cp.empty_like(velocity) if keep_linear else None
        parts = cp.empty((6, count), dtype=cp.float64)
        metrics = cp.empty(4, dtype=cp.float64)
        adv = _NULL if convection is None else convection
        alpha = _NULL if response is None else response
        self._check_parts((blocks, cols), (_THREADS,), (
            velocity, _NULL if pressure is None else pressure, _NULL if rhs is None else rhs,
            adv, alpha, _NULL if linear is None else linear, parts,
            *self._geometry, *self._lap_weights,
            np.float64(mass), np.float64(viscosity), np.float64(pressure_scale),
        ))
        self._finish_checks((1,), (_THREADS,), (parts, np.int32(count), alpha, metrics))
        return linear, metrics

    def diagnostics(
        self, velocity: cp.ndarray, r: cp.ndarray, linear: cp.ndarray, divergence: cp.ndarray,
        force: cp.ndarray,
    ) -> cp.ndarray:
        blocks = _blocks(self.grid.size)
        parts = cp.empty((4, blocks), dtype=cp.float64)
        result = cp.empty(len(self.DIAGNOSTIC_KEYS), dtype=cp.float64)
        self._diagnostic_parts((blocks,), (_THREADS,), (
            velocity, linear, force, parts, *self._geometry, *self._lengths,
        ))
        self._finish_diagnostics((1,), (_THREADS,), (
            parts, np.int32(blocks), r, divergence, self._area, self.nu, result,
        ))
        return result
