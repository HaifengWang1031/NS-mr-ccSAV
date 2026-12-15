"""FP64 Parseval pairing and full shifted-equation metrics on contiguous half-spectra."""
from __future__ import annotations

from functools import lru_cache

import cupy as cp
import numpy as np

from . import _reduction_kernels as kernels

# Bound the temporary storage per reduction. The grid-stride loops visit every mode.
_THREADS = 256
_MAX_BLOCKS = 512
_ELEMENTS_PER_BLOCK = 4*_THREADS


def _blocks(count: int) -> int:
    return min(_MAX_BLOCKS, (count+_ELEMENTS_PER_BLOCK-1)//_ELEMENTS_PER_BLOCK)


@lru_cache(maxsize=16)
def _dot_kernel(nx: int, *, sav: bool = False, ns_load: bool = False) -> cp.RawKernel:
    width = nx//2+1
    nyquist = width-1 if nx % 2 == 0 else -1
    return cp.RawKernel(kernels.COMMON + kernels.DOT, 'fourier_sav_pairs' if sav else 'fourier_pair',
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
    return cp.RawKernel(kernels.COMMON + kernels.RESPONSE, 'fourier_response_metrics',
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


def _stage_metrics(linear: cp.ndarray, partial: cp.ndarray, response: cp.ndarray
                   ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Both stage kernels reduce the same four maxima across all blocks."""
    defect, load, convection, vmax = partial.max(axis=1)
    scale = 1 + load + cp.abs(response)*convection
    return linear, defect/scale, vmax


@lru_cache(maxsize=16)
def _mhd_stage_kernel(ny: int, width: int, split: bool, band: tuple[int, int] | None) -> cp.RawKernel:
    by, bx = (0, 0) if band is None else band
    return cp.RawKernel(kernels.COMMON + kernels.MHD_STAGE, 'fourier_mhd_stage',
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
    return _stage_metrics(linear, partial, response)


@lru_cache(maxsize=16)
def _ns_stage_kernel(width: int, modes: int) -> cp.RawKernel:
    return cp.RawKernel(kernels.COMMON + kernels.NS_STAGE, 'fourier_ns_stage',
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
    return _stage_metrics(linear, partial, response)


@lru_cache(maxsize=16)
def _forced_kernel(nx: int, has_inverse: bool) -> cp.RawKernel:
    width = nx//2+1
    return cp.RawKernel(kernels.COMMON + kernels.DOT + kernels.FORCED_DIAGNOSTICS, 'fourier_forced_diagnostics',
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
    partial = cp.empty((len(kernels.FORCED_MOMENTS), blocks), dtype=cp.float64)
    _forced_kernel(nx, has_inverse)((blocks,), (_THREADS,),
                                    (z, force, inverse, small, large, np.uint64(count), partial))
    return partial.sum(axis=1)


@lru_cache(maxsize=1)
def _physical_max_kernel() -> cp.RawKernel:
    return cp.RawKernel(kernels.COMMON + kernels.PHYSICAL_MAX, 'fourier_physical_max', options=(f'-DTHREADS={_THREADS}',))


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
    return cp.RawKernel(kernels.COMMON + kernels.MHD_DIVERGENCE, 'fourier_mhd_divergence',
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
