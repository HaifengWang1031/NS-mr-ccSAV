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
        const double2* w, size_t count, double* partial
        #if NS_LOAD
        , const double* kx, const double* ky
        #endif
        ) {
    double values[4] = {0., 0., 0., 0.};
    for (size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
         i < count; i += size_t(gridDim.x) * THREADS) {
        const double2 a = v[i], b = w[i];
        #if NS_LOAD
        // Contract the two Cartesian loads directly. Retain the full load
        // norm for the Cauchy bound, including its longitudinal component.
        const double2 u = load[i], y = load[count+i];
        const double xk = kx[i%WIDTH], yk = ky[i/WIDTH];
        const double r = i ? sqrt(1./(xk*xk+yk*yk)) : 0.;
        const double2 g = i ? make_double2((xk*y.y-yk*u.y)*r, (yk*u.x-xk*y.x)*r)
                            : make_double2(u.x, y.x);
        const double norm2 = u.x*u.x+u.y*u.y+y.x*y.x+y.y*y.y;
        #else
        const double2 g = load[i];
        const double norm2 = g.x*g.x+g.y*g.y;
        #endif
        const double weight = multiplicity(i);
        values[0] += weight * (g.x * a.x + g.y * a.y);
        values[1] += weight * (g.x * b.x + g.y * b.y);
        values[2] += weight * norm2;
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
    // Each load has two planes. NS returns one transverse plane and pressure.
    constexpr size_t stride = 2 * modes;
    const size_t column = blockIdx.x / blocks;
    const int tile = blockIdx.x % blocks;
    z += column * (IS_MHD ? stride : modes);
    rhs += column * stride;
    double values[3] = {0., 0., 0.};
    for (size_t i = size_t(tile) * THREADS + threadIdx.x; i < stride; i += size_t(blocks) * THREADS) {
        const size_t j = i % modes;
        const size_t k = SPLIT_DAMPING ? i : j;
        const double diagonal = mass + shift * damping[k];
        const double2 a = z[IS_MHD ? i : j], f = rhs[i];
        double2 v = a;
        if (!IS_MHD) {
            // Decode the component tested against this Cartesian RHS plane.
            if (j == 0) {
                v = make_double2(i < modes ? a.x : a.y, 0.);
            } else {
                const double kxj = kx[j % WIDTH], kyj = ky[j / WIDTH];
                const double e = (i < modes ? -kyj : kxj) * sqrt(1./(kxj*kxj + kyj*kyj));
                v = make_double2(-e*a.y, e*a.x);
            }
        }
        double x = diagonal * v.x - f.x, y = diagonal * v.y - f.y;
        if (!IS_MHD) {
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


_NS_STAGE = r'''
extern "C" __global__ void fourier_ns_stage(const double2* z, const double2* p,
        const double2* rhs, const double2* convection, const double* k2,
        const double* kx, const double* ky, double shift, double dt, const double* response,
        double2* linear, double* partial) {
    constexpr size_t modes = MODES;
    const double c = *response;
    double values[4] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < modes;
         i += size_t(gridDim.x)*THREADS) {
        const double2 a = z[i], pressure = p[i];
        const double k = k2[i], x = kx[i % WIDTH], y = ky[i / WIDTH];
        const double2 l = make_double2(k*a.x, k*a.y);
        linear[i] = l;
        const double2 h = make_double2(a.x + shift*l.x, a.y + shift*l.y);
        const double inv = i == 0 ? 0. : sqrt(1./k);
        // Expand the shifted velocity once per mode. At zero h packs two real means.
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            const double wave = d == 0 ? x : y;
            const double e = (d == 0 ? -y : x)*inv;
            const double2 v = i == 0 ? make_double2(d == 0 ? h.x : h.y, 0.)
                                     : make_double2(-e*h.y, e*h.x);
            const size_t j = i + d*modes;
            const double2 f = rhs[j], g = convection[j];
            const double re = v.x - dt*(wave*pressure.y) - f.x + c*g.x;
            const double im = v.y + dt*(wave*pressure.x) - f.y + c*g.y;
            values[0] = checked_max(values[0], modulus(re, im));
            values[1] = checked_max(values[1], modulus(f.x, f.y));
            values[2] = checked_max(values[2], modulus(g.x, g.y));
        }
        values[3] = checked_max(values[3], modulus(a.x, a.y));
    }
    store_block<4, true>(values, partial, gridDim.x, blockIdx.x);
}
'''


_MHD_STAGE = r'''
extern "C" __global__ void fourier_mhd_stage(const double2* z, const double2* rhs,
        const double2* convection, const double* damping, double shift, const double* coupling,
        double2* linear, double* partial) {
    constexpr size_t modes = MODES;
    const double c = *coupling;
    double values[4] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < 2*modes;
         i += size_t(gridDim.x)*THREADS) {
        const size_t j = i % modes;
        const double k = damping[SPLIT_DAMPING ? i : j];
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

extern "C" __global__ void fourier_forced_diagnostics(const double2* z, const double2* f,
    const double* inverse, const double* small, const double* large,
    size_t count, double* partial) {
    double sums[10] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < count;
         i += size_t(gridDim.x)*THREADS) {
        const double w = multiplicity(i);
        const double2 u = z[i], b = z[count+i];
        // The real pair includes both Cartesian means in the packed origin.
        const double eu = w*conjugate_pair(u,u), eb = w*conjugate_pair(b,b);
        const double pb = w*conjugate_pair(b,f[count+i]);
        // a = -b/|k| and g_a = -f_B/|k|. Their products use |k|^-2, zero at k=0.
        const double inv = inverse[i], q = eb*inv, e = eu+eb;
        sums[0] += .5*eu;
        sums[1] += .5*eb;
        sums[2] += w*conjugate_pair(u,f[i]);
        sums[3] += pb;
        sums[4] += .5*q;
        sums[5] += pb*inv;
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
        const double x = kx[i%WIDTH], y = ky[i%plane/WIDTH];
        // Differentiate the decoded components, retaining roundoff in k dot u.
        const double k2 = x*x + y*y;
        const double inv = k2 == 0. ? 0. : sqrt(1./k2);
        const double ex = -y*inv, ey = x*inv;
        const double2 a = z[i];
        const double2 u = make_double2(-ex*a.y, ex*a.x);
        const double2 v = make_double2(-ey*a.y, ey*a.x);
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
def _dot_kernel(nx: int, *, sav: bool = False, ns_load: bool = False) -> cp.RawKernel:
    width = nx//2+1
    nyquist = width-1 if nx % 2 == 0 else -1
    return cp.RawKernel(_COMMON+_DOT, 'fourier_sav_pairs' if sav else 'fourier_pair',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}',
                                 f'-DWIDTH={width}', f'-DNYQUIST={nyquist}', f'-DNS_LOAD={int(ns_load)}'))


def inner(a: cp.ndarray, b: cp.ndarray, nx: int, area: float) -> cp.ndarray:
    """Pair equally shaped contiguous complex128 spectra, including both MHD fields."""
    blocks = _blocks(a.size)
    sums = cp.empty(blocks, dtype=cp.float64)
    _dot_kernel(nx)((blocks,), (_THREADS,), (a, b, np.uint64(a.size), sums))
    return area*sums.sum()


def sav_pairings(load: cp.ndarray, v: cp.ndarray, w: cp.ndarray, nx: int,
                 area: float, *, ns_waves: tuple[cp.ndarray, cp.ndarray] | None = None
                 ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Return the two response pairings and the squared norms for the Cauchy bound."""
    if v.shape != w.shape or load.size != v.size*(2 if ns_waves is not None else 1):
        raise ValueError('Incompatible Fourier load and response shapes')
    blocks = _blocks(v.size)
    partial = cp.empty((4, blocks), dtype=cp.float64)
    args = (load, v, w, np.uint64(v.size), partial, *(ns_waves or ()))
    _dot_kernel(nx, sav=True, ns_load=ns_waves is not None)((blocks,), (_THREADS,), args)
    alpha, beta, load_squared, response_squared = area*partial.sum(axis=1)
    return alpha, beta, load_squared, response_squared


@lru_cache(maxsize=16)
def _response_kernel(width: int, modes: int, is_mhd: bool, split: bool) -> cp.RawKernel:
    return cp.RawKernel(_COMMON+_RESPONSE, 'fourier_response_metrics',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}',
                                 f'-DWIDTH={width}', f'-DMODES={modes}',
                                 f'-DIS_MHD={int(is_mhd)}', f'-DSPLIT_DAMPING={int(split)}'))


def _check_mhd(z: cp.ndarray, *loads: cp.ndarray, batched: bool = False) -> None:
    """The raw kernels address one contiguous complex plane per field."""
    if (z.ndim != (5 if batched else 4) or z.shape[-4:-2] != (2, 1)
            or any(a.shape != z.shape or a.dtype != cp.complex128 or not a.flags.c_contiguous
                   for a in (z, *loads))):
        raise ValueError('Expected contiguous complex128 MHD coordinates (...,2,1,ny,nk)')


def response_metrics(z: cp.ndarray, p: cp.ndarray, rhs: cp.ndarray, damping: cp.ndarray,
                     kx: cp.ndarray, ky: cp.ndarray, mass: float, shift: float, *,
                     is_mhd: bool) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Per RHS max of the full equation defect, load and solution magnitudes."""
    if is_mhd:
        _check_mhd(z, rhs, batched=True)
    else:
        grid = (ky.size, kx.size)
        if (z.shape != (rhs.shape[0], 1, *grid) or p.shape != (rhs.shape[0], *grid)
                or rhs.shape != (z.shape[0], 2, *grid)
                or any(a.dtype != cp.complex128 or not a.flags.c_contiguous for a in (z, p, rhs))):
            raise ValueError('Expected contiguous NS coordinates, pressure and Cartesian loads')
    ny, width = z.shape[-2:]
    modes = ny*width
    blocks = _blocks(rhs.size//rhs.shape[0])
    partial = cp.empty((z.shape[0], 3, blocks), dtype=cp.float64)
    _response_kernel(width, modes, is_mhd, damping.size == 2*modes)(
        (blocks*z.shape[0],), (_THREADS,),
        (z, p, rhs, damping, kx, ky, np.float64(mass), np.float64(shift), np.int32(blocks), partial),
    )
    maxima = partial.max(axis=-1)
    return maxima[:, 0], maxima[:, 1], maxima[:, 2]


@lru_cache(maxsize=16)
def _mhd_stage_kernel(ny: int, width: int, split: bool, band: tuple[int, int] | None) -> cp.RawKernel:
    by, bx = (0, 0) if band is None else band
    return cp.RawKernel(_COMMON+_MHD_STAGE, 'fourier_mhd_stage',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}', f'-DMODES={ny*width}',
                                 f'-DSPLIT_DAMPING={int(split)}', f'-DNY={ny}', f'-DWIDTH={width}',
                                 f'-DBAND_X={bx}', f'-DBAND_Y={by}'))


def mhd_stage_metrics(z: cp.ndarray, rhs: cp.ndarray, convection: cp.ndarray,
                            damping: cp.ndarray, shift: float, response: cp.ndarray, *,
                            band: tuple[int, int] | None = None) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Return the linear field, relative full momentum defect, and velocity scale."""
    _check_mhd(z, rhs, convection)
    ny, width = z.shape[-2:]
    modes = ny*width
    blocks = _blocks(z.size)
    linear = cp.empty_like(z) if band is None else cp.empty((*z.shape[:-2], *band), dtype=z.dtype)
    partial = cp.empty((4, blocks), dtype=cp.float64)
    _mhd_stage_kernel(ny, width, damping.size == 2*modes, band)(
        (blocks,), (_THREADS,), (z, rhs, convection, damping, np.float64(shift), response, linear, partial),
    )
    defect, load, adv, vmax = partial.max(axis=1)
    return linear, defect/(1+load+cp.abs(response)*adv), vmax


@lru_cache(maxsize=16)
def _ns_stage_kernel(width: int, modes: int) -> cp.RawKernel:
    return cp.RawKernel(_COMMON+_NS_STAGE, 'fourier_ns_stage',
                        options=('--fmad=false', f'-DTHREADS={_THREADS}',
                                 f'-DWIDTH={width}', f'-DMODES={modes}'))


def ns_stage_metrics(z: cp.ndarray, p: cp.ndarray, rhs: cp.ndarray, convection: cp.ndarray,
                     damping: cp.ndarray, kx: cp.ndarray, ky: cp.ndarray, shift: float,
                     dt: float, response: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Keep k²z for later stages and check both Cartesian equations, including pressure."""
    grid = (ky.size, kx.size)
    if (z.shape != (1, *grid) or p.shape != grid or damping.shape != grid
            or rhs.shape != (2, *grid) or convection.shape != rhs.shape or response.size != 1
            or any(a.dtype != cp.complex128 or not a.flags.c_contiguous for a in (z, p, rhs, convection))
            or any(a.dtype != cp.float64 or not a.flags.c_contiguous for a in (damping, kx, ky, response))):
        raise ValueError('Expected contiguous NS coordinates, pressure, Cartesian loads and k² multiplier')
    blocks = _blocks(z.size)
    linear = cp.empty_like(z)
    partial = cp.empty((4, blocks), dtype=cp.float64)
    _ns_stage_kernel(kx.size, z.size)(
        (blocks,), (_THREADS,), (z, p, rhs, convection, damping, kx, ky,
                                 np.float64(shift), np.float64(dt), response, linear, partial),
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
    _check_mhd(z, force)
    if (z.shape[-2:] != (ky.size, kx.size) or kx.size != nx//2+1
            or any(a.shape != z.shape[-2:] or a.dtype != cp.float64 or not a.flags.c_contiguous
                   for a in (inverse, small, large))):
        raise ValueError('Expected wavenumbers and contiguous float64 multipliers on the same half-grid')
    count = z.shape[-2]*z.shape[-1]
    blocks = _blocks(count)
    partial = cp.empty((10, blocks), dtype=cp.float64)
    _forced_kernel(nx, has_inverse)((blocks,), (_THREADS,),
                                    (z, force, inverse, small, large, np.uint64(count), partial))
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
    _check_mhd(z)
    ny, width = z.shape[-2:]
    blocks = _blocks(2*ny*width)
    divergence = cp.empty((2, ny, width), dtype=z.dtype)
    partial = cp.empty(blocks, dtype=cp.float64)
    _mhd_divergence_kernel(ny, width)((blocks,), (_THREADS,), (z, kx, ky, divergence, partial))
    return divergence, partial.max()
