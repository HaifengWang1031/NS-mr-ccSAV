"""FP64 Parseval pairing and full shifted-equation metrics on contiguous half-spectra."""
from __future__ import annotations

from functools import lru_cache

import cupy as cp
import numpy as np

# Bound the temporary storage per reduction. The grid-stride loops visit every mode.
_THREADS = 256
_MAX_BLOCKS = 512
_ELEMENTS_PER_BLOCK = 4*_THREADS

_COMMON = r'''
__device__ inline double checked_max(double a, double b) {
    return isnan(a) || a > b ? a : b;
}

__device__ inline double modulus(double x, double y) {
    if (x == 0.) return fabs(y);
    if (y == 0.) return fabs(x);
    // Preserve hypot at extreme magnitudes and for nonfinite inputs.
    const double hi = fmax(fabs(x), fabs(y));
    return hi >= 1.e-150 && hi <= 1.e150 && !isnan(x) && !isnan(y)
        ? sqrt(x*x + y*y) : hypot(x, y);
}

template<bool Maximum>
__device__ inline double merge(double a, double b) {
    return Maximum ? checked_max(a, b) : a + b;
}

template<int N, bool Maximum>
__device__ void store_block(double (&values)[N], double* partial, int blocks, int tile) {
    constexpr int warps = THREADS / 32;
    __shared__ double scratch[N][warps];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        double value = values[i];
        for (int s = 16; s > 0; s >>= 1)
            value = merge<Maximum>(value, __shfl_down_sync(0xffffffff, value, s));
        if (lane == 0) scratch[i][warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            double value = lane < warps ? scratch[i][lane] : 0.;
            for (int s = warps / 2; s > 0; s >>= 1)
                value = merge<Maximum>(value, __shfl_down_sync(0xffffffff, value, s));
            if (lane == 0) partial[i * blocks + tile] = value;
        }
    }
}
'''

_DOT = r'''
__device__ inline double multiplicity(size_t i) {
    const int column = i % WIDTH;
    return column == 0 || column == NYQUIST ? 1. : 2.;
}

extern "C" __global__ void fourier_pair(const double2* a, const double2* b,
                                         size_t count, double* partial) {
    double values[1] = {0.};
    for (size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
         i < count; i += size_t(gridDim.x) * THREADS) {
        const double2 x = a[i], y = b[i];
        values[0] += multiplicity(i) * (x.x * y.x + x.y * y.y);
    }
    store_block<1, false>(values, partial, gridDim.x, blockIdx.x);
}

extern "C" __global__ void fourier_sav_pairs(const double2* load, const double2* v,
        const double2* w, size_t count, double* partial) {
    double values[4] = {0., 0., 0., 0.};
    for (size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
         i < count; i += size_t(gridDim.x) * THREADS) {
        const double2 g = load[i], a = v[i], b = w[i];
        const double weight = multiplicity(i);
        values[0] += weight * (g.x * a.x + g.y * a.y);
        values[1] += weight * (g.x * b.x + g.y * b.y);
        values[2] += weight * (g.x * g.x + g.y * g.y);
        values[3] += weight * (b.x * b.x + b.y * b.y);
    }
    store_block<4, false>(values, partial, gridDim.x, blockIdx.x);
}
'''

_RESPONSE = r'''
extern "C" __global__ void fourier_response_metrics(const double2* z, const double2* p,
        const double2* rhs, const double* damping, const double* kx, const double* ky,
        double mass, double shift, int blocks, double* partial) {
    constexpr size_t modes = MODES;
    constexpr size_t stride = (PROJECTED ? 4 : 2) * modes;
    const size_t column = blockIdx.x / blocks;
    const int tile = blockIdx.x % blocks;
    z += column * stride;
    rhs += column * stride;
    double values[3] = {0., 0., 0.};
    for (size_t i = size_t(tile) * THREADS + threadIdx.x; i < stride; i += size_t(blocks) * THREADS) {
        const size_t j = i % modes;
        const size_t k = SPLIT_DAMPING ? (i / (2*modes)) * modes + j : j;
        const double diagonal = mass + shift * damping[k];
        const double2 v = z[i], f = rhs[i];
        double x = diagonal * v.x - f.x, y = diagonal * v.y - f.y;
        if (!PROJECTED) {
            const double2 pi = p[column * modes + j];
            const double wave = i < modes ? kx[j % WIDTH] : ky[j / WIDTH];
            x -= wave * pi.y;
            y += wave * pi.x;
        }
        values[0] = checked_max(values[0], modulus(x, y));
        values[1] = checked_max(values[1], modulus(f.x, f.y));
        values[2] = checked_max(values[2], modulus(v.x, v.y));
    }
    store_block<3, true>(values, partial + column * 3 * blocks, blocks, tile);
}
'''


_PROJECTED_STAGE = r'''
extern "C" __global__ void fourier_projected_stage(const double2* z, const double2* rhs,
        const double2* convection, const double* damping, double shift, const double* coupling,
        double2* linear, double* partial) {
    constexpr size_t modes = MODES;
    const double c = *coupling;
    double values[4] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < 4*modes;
         i += size_t(gridDim.x)*THREADS) {
        const size_t j = i % modes;
        const double k = damping[SPLIT_DAMPING ? (i/(2*modes))*modes+j : j];
        const double2 v = z[i], f = rhs[i], g = convection[i];
        const double2 l = make_double2(k*v.x, k*v.y);
        // Retain only the strict band while checking every full-grid mode.
        #if BAND_X
        const size_t x_idx = j % WIDTH, y_idx = j / WIDTH;
        constexpr size_t half = BAND_Y/2;
        if (x_idx < BAND_X && (y_idx <= half || y_idx >= NY-half)) {
            const size_t row = y_idx <= half ? y_idx : y_idx+size_t(BAND_Y)-NY;
            linear[(i/modes*BAND_Y+row)*BAND_X+x_idx] = l;
        }
        #else
        linear[i] = l;
        #endif
        const double x = v.x + shift*l.x - f.x + c*g.x;
        const double y = v.y + shift*l.y - f.y + c*g.y;
        values[0] = checked_max(values[0], modulus(x, y));
        values[1] = checked_max(values[1], modulus(f.x, f.y));
        values[2] = checked_max(values[2], modulus(g.x, g.y));
        values[3] = checked_max(values[3], modulus(v.x, v.y));
    }
    store_block<4, true>(values, partial, gridDim.x, blockIdx.x);
}
'''

_FORCED_DIAGNOSTICS = r'''
__device__ inline double conjugate_pair(double2 a, double2 b) {
    return a.x*b.x + a.y*b.y;
}

__device__ inline double2 potential(double2 x, double2 y, double kx, double ky, double inverse) {
    return make_double2(-(kx*y.y-ky*x.y)*inverse, (kx*y.x-ky*x.x)*inverse);
}

extern "C" __global__ void fourier_forced_diagnostics(const double2* z, const double2* f,
    const double* kx, const double* ky, const double* inverse, const double* small, const double* large,
    size_t count, double* partial) {
    double sums[10] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < count;
         i += size_t(gridDim.x)*THREADS) {
        const size_t x = i % WIDTH;
        const double w = multiplicity(i);
        const double2 ux = z[i], uy = z[count+i], bx = z[2*count+i], by = z[3*count+i];
        const double2 fx = f[i], fy = f[count+i], gx = f[2*count+i], gy = f[3*count+i];
        const double k = kx[x], l = ky[i/WIDTH], inv = inverse[i];
        const double2 a = potential(bx,by,k,l,inv), ga = potential(gx,gy,k,l,inv);
        const double eu = w*(conjugate_pair(ux,ux)+conjugate_pair(uy,uy));
        const double eb = w*(conjugate_pair(bx,bx)+conjugate_pair(by,by));
        const double q = w*conjugate_pair(a,a), e = eu+eb;
        sums[0] += .5*eu;
        sums[1] += .5*eb;
        sums[2] += w*(conjugate_pair(ux,fx)+conjugate_pair(uy,fy));
        sums[3] += w*(conjugate_pair(bx,gx)+conjugate_pair(by,gy));
        sums[4] += .5*q;
        sums[5] += w*conjugate_pair(a,ga);
        sums[6] += small[i]*e;
        sums[7] += small[i]*q;
        if (HAS_INVERSE) {
            sums[8] += large[i]*e;
            sums[9] += large[i]*q;
        }
    }
    store_block<10, false>(sums, partial, gridDim.x, blockIdx.x);
}
'''


_PHYSICAL_MAX = r'''
extern "C" __global__ void fourier_physical_max(const double* z, size_t count,
                                                int blocks, double* partial) {
    const size_t plane = blockIdx.x / blocks;
    const int tile = blockIdx.x % blocks;
    z += plane * count;
    double values[1] = {};
    for (size_t i = size_t(tile)*THREADS + threadIdx.x; i < count;
         i += size_t(blocks)*THREADS) {
        values[0] = checked_max(values[0], fabs(z[i]));
    }
    store_block<1, true>(values, partial + plane*blocks, blocks, tile);
}
'''


_MHD_DIVERGENCE = r'''
extern "C" __global__ void fourier_mhd_divergence(const double2* z, const double* kx,
        const double* ky, double2* out, double* partial) {
    constexpr size_t plane = NY*WIDTH;
    double values[1] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS+threadIdx.x; i < 2*plane;
         i += size_t(gridDim.x)*THREADS) {
        const size_t slot = i/plane*2*plane+i%plane;
        const double x = kx[i%WIDTH], y = ky[i%plane/WIDTH];
        const double2 u = z[slot], v = z[slot+plane];
        const double re = -(x*u.y+y*v.y), im = x*u.x+y*v.x;
        out[i] = make_double2(re, im);
        values[0] = checked_max(values[0], modulus(re, im));
    }
    store_block<1, true>(values, partial, gridDim.x, blockIdx.x);
}
'''


def _blocks(count: int) -> int:
    return min(_MAX_BLOCKS, (count+_ELEMENTS_PER_BLOCK-1)//_ELEMENTS_PER_BLOCK)


@lru_cache(maxsize=16)
def _dot_kernel(nx: int, *, sav: bool = False) -> cp.RawKernel:
    width = nx//2+1
    nyquist = width-1 if nx % 2 == 0 else -1
    return cp.RawKernel(_COMMON+_DOT, 'fourier_sav_pairs' if sav else 'fourier_pair',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}',
                                 f'-DWIDTH={width}', f'-DNYQUIST={nyquist}'))


def inner(a: cp.ndarray, b: cp.ndarray, nx: int, area: float) -> cp.ndarray:
    """Pair equally shaped contiguous complex128 spectra, including both MHD fields."""
    blocks = _blocks(a.size)
    sums = cp.empty(blocks, dtype=cp.float64)
    _dot_kernel(nx)((blocks,), (_THREADS,), (a, b, np.uint64(a.size), sums))
    return area*sums.sum()


def sav_pairings(load: cp.ndarray, v: cp.ndarray, w: cp.ndarray, nx: int,
                 area: float) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Return the two response pairings and the squared norms for the Cauchy bound."""
    blocks = _blocks(load.size)
    partial = cp.empty((4, blocks), dtype=cp.float64)
    _dot_kernel(nx, sav=True)((blocks,), (_THREADS,), (load, v, w, np.uint64(load.size), partial))
    alpha, beta, load_squared, response_squared = area*partial.sum(axis=1)
    return alpha, beta, load_squared, response_squared


@lru_cache(maxsize=16)
def _response_kernel(width: int, modes: int, projected: bool, split: bool) -> cp.RawKernel:
    return cp.RawKernel(_COMMON+_RESPONSE, 'fourier_response_metrics',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}',
                                 f'-DWIDTH={width}', f'-DMODES={modes}',
                                 f'-DPROJECTED={int(projected)}', f'-DSPLIT_DAMPING={int(split)}'))


def response_metrics(z: cp.ndarray, p: cp.ndarray, rhs: cp.ndarray, damping: cp.ndarray,
                     kx: cp.ndarray, ky: cp.ndarray, mass: float, shift: float, *,
                     projected: bool) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Per RHS max of the full equation defect, load and solution magnitudes."""
    ny, width = z.shape[-2:]
    modes = ny*width
    blocks = _blocks(z.size//z.shape[0])
    partial = cp.empty((z.shape[0], 3, blocks), dtype=cp.float64)
    _response_kernel(width, modes, projected, damping.size == 2*modes)(
        (blocks*z.shape[0],), (_THREADS,),
        (z, p, rhs, damping, kx, ky, np.float64(mass), np.float64(shift), np.int32(blocks), partial),
    )
    maxima = partial.max(axis=-1)
    return maxima[:, 0], maxima[:, 1], maxima[:, 2]


@lru_cache(maxsize=16)
def _projected_stage_kernel(ny: int, width: int, split: bool, band: tuple[int, int] | None) -> cp.RawKernel:
    by, bx = (0, 0) if band is None else band
    return cp.RawKernel(_COMMON+_PROJECTED_STAGE, 'fourier_projected_stage',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}', f'-DMODES={ny*width}',
                                 f'-DSPLIT_DAMPING={int(split)}', f'-DNY={ny}', f'-DWIDTH={width}',
                                 f'-DBAND_X={bx}', f'-DBAND_Y={by}'))


def projected_stage_metrics(z: cp.ndarray, rhs: cp.ndarray, convection: cp.ndarray,
                            damping: cp.ndarray, shift: float, response: cp.ndarray, *,
                            band: tuple[int, int] | None = None) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Return the linear field, relative full momentum defect, and velocity scale."""
    ny, width = z.shape[-2:]
    modes = ny*width
    blocks = _blocks(z.size)
    linear = cp.empty_like(z) if band is None else cp.empty((*z.shape[:-2], *band), dtype=z.dtype)
    partial = cp.empty((4, blocks), dtype=cp.float64)
    _projected_stage_kernel(ny, width, damping.size == 2*modes, band)(
        (blocks,), (_THREADS,), (z, rhs, convection, damping, np.float64(shift), response, linear, partial),
    )
    defect, load, adv, vmax = partial.max(axis=1)
    return linear, defect/(1+load+cp.abs(response)*adv), vmax


@lru_cache(maxsize=16)
def _forced_kernel(nx: int, has_inverse: bool) -> cp.RawKernel:
    width = nx//2+1
    return cp.RawKernel(_COMMON+_DOT+_FORCED_DIAGNOSTICS, 'fourier_forced_diagnostics',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}', f'-DWIDTH={width}',
                                 f'-DNYQUIST={width-1 if nx%2 == 0 else -1}', f'-DHAS_INVERSE={int(has_inverse)}'))


def forced_diagnostic_moments(z: cp.ndarray, force: cp.ndarray, kx: cp.ndarray, ky: cp.ndarray,
                              inverse: cp.ndarray, small: cp.ndarray, large: cp.ndarray, nx: int, *,
                              has_inverse: bool) -> cp.ndarray:
    """Compute the area-averaged energy, work, flux-potential, and dissipation sums."""
    count = z.shape[-2]*z.shape[-1]
    blocks = _blocks(count)
    partial = cp.empty((10, blocks), dtype=cp.float64)
    _forced_kernel(nx, has_inverse)((blocks,), (_THREADS,),
                                    (z, force, kx, ky, inverse, small, large, np.uint64(count), partial))
    return partial.sum(axis=1)


@lru_cache(maxsize=1)
def _physical_max_kernel() -> cp.RawKernel:
    return cp.RawKernel(_COMMON+_PHYSICAL_MAX, 'fourier_physical_max', options=(f'-DTHREADS={_THREADS}',))


def physical_absmax(samples: cp.ndarray) -> cp.ndarray:
    """Absolute maximum of each contiguous real plane, including nonfinite values."""
    count = samples.shape[-2]*samples.shape[-1]
    planes = samples.size//count
    blocks = _blocks(count)
    partial = cp.empty((planes, blocks), dtype=cp.float64)
    _physical_max_kernel()((planes*blocks,), (_THREADS,),
                           (samples, np.uint64(count), np.int32(blocks), partial))
    return partial.max(axis=-1).reshape(samples.shape[:-2])


@lru_cache(maxsize=16)
def _mhd_divergence_kernel(ny: int, width: int) -> cp.RawKernel:
    return cp.RawKernel(_COMMON+_MHD_DIVERGENCE, 'fourier_mhd_divergence',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}', f'-DNY={ny}', f'-DWIDTH={width}'))


def mhd_divergence(z: cp.ndarray, kx: cp.ndarray, ky: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """Build the two full C2R inputs and reduce their joint spectral maximum."""
    ny, width = z.shape[-2:]
    blocks = _blocks(2*ny*width)
    divergence = cp.empty((2, ny, width), dtype=z.dtype)
    partial = cp.empty(blocks, dtype=cp.float64)
    _mhd_divergence_kernel(ny, width)((blocks,), (_THREADS,), (z, kx, ky, divergence, partial))
    return divergence, partial.max()
