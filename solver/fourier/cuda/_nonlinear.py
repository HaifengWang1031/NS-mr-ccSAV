"""Dealiased quadratic loads on resident Fourier coefficients."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
from cupyx.scipy.fft import fft, ifft, irfft, rfft

if TYPE_CHECKING:
    from ._operators import Operators


# Keep the single batched cuFFT on smaller grids.
_MHD_TILE_POINTS = 1 << 22
_MHD_TILE_ROWS = 256


_NS_FLUX = cp.ElementwiseKernel(
    'float64 u, float64 v', 'float64 xx, float64 xy, float64 yy',
    'xx = u * u; xy = u * v; yy = v * v;',
    'fourier_ns_flux',
)
_NS_FLUX_DIVERGENCE = cp.ElementwiseKernel(
    'complex128 xx, complex128 xy, complex128 yy, float64 kx, float64 ky, bool keep, float64 inv_size',
    'complex128 out_u, complex128 out_v',
    '''const double scale = keep ? inv_size : 0.;
       const auto x = kx * (scale * xx) + ky * (scale * xy);
       const auto y = kx * (scale * xy) + ky * (scale * yy);
       out_u = complex<double>(-x.imag(), x.real());
       out_v = complex<double>(-y.imag(), y.real());''',
    'fourier_ns_flux_divergence',
)
_NS_KINEMATICS = cp.ElementwiseKernel(
    'complex128 u, complex128 v, float64 kx, float64 ky',
    'complex128 copy_u, complex128 copy_v, complex128 rotation, complex128 divergence',
    '''copy_u = u;
       copy_v = v;
       const auto curl = kx * v - ky * u;
       const auto div = kx * u + ky * v;
       rotation = complex<double>(-curl.imag(), curl.real());
       divergence = complex<double>(-div.imag(), div.real());''',
    'fourier_ns_kinematics', options=('--fmad=false',),
)
_NS_SKEW_PRODUCTS = cp.ElementwiseKernel(
    'float64 u, float64 v, float64 omega, float64 div', 'float64 ax, float64 ay, float64 energy',
    '''ax = -v * omega + .5 * u * div;
       ay = u * omega + .5 * v * div;
       energy = .5 * (u * u + v * v);''',
    'fourier_ns_rotational_products',
)
_NS_SKEW_OUTPUT = cp.ElementwiseKernel(
    'complex128 ax, complex128 ay, complex128 energy, float64 kx, float64 ky, bool keep, float64 inv_size',
    'complex128 out_u, complex128 out_v',
    '''const double scale = keep ? inv_size : 0.;
       const complex<double> ie = scale * complex<double>(-energy.imag(), energy.real());
       out_u = scale * ax + kx * ie;
       out_v = scale * ay + ky * ie;''',
    'fourier_ns_rotational_output',
)
_MHD_PRODUCTS = cp.ElementwiseKernel(
    'float64 u, float64 v, float64 bx, float64 by',
    'float64 diff, float64 shear, float64 emf',
    '''diff = (u * u - bx * bx) - (v * v - by * by);
       shear = u * v - bx * by;
       emf = u * by - v * bx;''',
    'fourier_mhd_products',
)
_MHD_OUTPUT = cp.ElementwiseKernel(
    'complex128 diff, complex128 shear, complex128 emf, '
    'float64 kx, float64 ky, float64 inverse_k2, bool keep, float64 inv_size',
    'complex128 momentum, complex128 induction',
    '''const double scale = keep ? inv_size : 0.;
       const double inverse_norm = sqrt(inverse_k2);
       momentum = ((kx * kx - ky * ky) * (shear * scale)
                   - (kx * ky) * (diff * scale)) * inverse_norm;
       induction = ((kx * kx + ky * ky) * inverse_norm) * (emf * scale);''',
    'fourier_mhd_output',
)


def navier_stokes(ops: Operators, velocity: cp.ndarray, *, coordinates: bool = False) -> cp.ndarray:
    """Use flux divergence for transverse coordinates and skew form for general inputs."""
    if coordinates:
        fields = ops.expand(velocity)
        multiply, assemble = _NS_FLUX, _NS_FLUX_DIVERGENCE
    else:
        fields = cp.empty((4, *velocity.shape[-2:]), dtype=cp.complex128)
        _NS_KINEMATICS(*velocity, ops.kx, ops.ky, *fields)
        multiply, assemble = _NS_SKEW_PRODUCTS, _NS_SKEW_OUTPUT
    samples = ops.to_physical(fields, overwrite=True)
    del fields
    products = cp.empty((3, *samples.shape[-2:]), dtype=cp.float64)
    multiply(*samples, *products)
    del samples
    # Fuse forward normalization and the strict cutoff into the output sweep.
    modes = cp.fft.rfft2(products)
    del products
    # Pressure recovery needs the complete two-component load in both paths.
    result = cp.empty((2, *velocity.shape[-2:]), dtype=cp.complex128)
    assemble(*modes, ops.kx, ops.ky, ops.mask, ops.inverse_size, *result)
    return result


def mhd(ops: Operators, velocity: cp.ndarray) -> cp.ndarray:
    """Contract both flux divergences with the conjugate of i*(-ky,kx)/|k|."""
    if ops.space.nx*ops.space.ny >= _MHD_TILE_POINTS:
        return _tiled_mhd(ops, velocity)
    (u, v), (bx, by) = ops.to_physical(ops.expand(velocity), overwrite=True)
    products = cp.empty((3, *u.shape), dtype=cp.float64)
    _MHD_PRODUCTS(u, v, bx, by, *products)
    del u, v, bx, by
    modes = cp.fft.rfft2(products)
    del products
    result = cp.empty_like(velocity)
    _MHD_OUTPUT(*modes, ops.kx, ops.ky, ops.inverse_k2, ops.mask,
                ops.inverse_size, result[0, 0], result[1, 0])
    return result


def _tiled_mhd(ops: Operators, velocity: cp.ndarray, *, compact: bool = False) -> cp.ndarray:
    """Evaluate all physical points but transform only useful x modes along y."""
    ny, nx = ops.space.shape
    end = (nx-1)//3+1  # Strict |kx index| < nx/3, including zero.
    # Expand only the retained x bins before the in-place y transform.
    columns = cp.ascontiguousarray(ops.expand(velocity[..., :end]).swapaxes(-1, -2))
    y_samples = ifft(columns, axis=-1, norm='forward', overwrite_x=True).swapaxes(-1, -2)
    del columns
    kept = cp.empty((3, end, ny), dtype=cp.complex128)
    tile = min(_MHD_TILE_ROWS, ny)
    products = cp.empty((3, tile, nx), dtype=cp.float64)
    for start in range(0, ny, tile):
        height = min(tile, ny-start)
        rows = slice(start, start+height)
        work = products if height == tile else products[:, :height]
        (u, v), (bx, by) = irfft(y_samples[..., rows, :], nx, axis=-1, norm='forward', overwrite_x=True)
        _MHD_PRODUCTS(u, v, bx, by, *work)
        del u, v, bx, by
        # Forward x on this slab, discarding bins before any y FFT.
        kept[..., rows] = rfft(work, axis=-1)[..., :end].swapaxes(-1, -2)
    del y_samples, products, work
    modes = fft(kept, axis=-1, overwrite_x=True).swapaxes(-1, -2)
    if compact:
        half = (ny-1)//3
        result = cp.empty((*velocity.shape[:-2], 2*half+1, end), dtype=velocity.dtype)
        for src, dst in ((slice(0, half+1), slice(0, half+1)),
                         (slice(ny-half, ny), slice(half+1, 2*half+1))):
            _MHD_OUTPUT(*modes[:, src], ops.kx[:, :end], ops.ky[src], ops.inverse_k2[src, :end],
                        ops.mask[src, :end], ops.inverse_size, result[0, 0, dst], result[1, 0, dst])
        return result
    result = cp.empty_like(velocity)
    result[..., end:] = 0.
    _MHD_OUTPUT(*modes, ops.kx[:, :end], ops.ky, ops.inverse_k2[:, :end], ops.mask[:, :end],
                ops.inverse_size, result[0, 0, :, :end], result[1, 0, :, :end])
    return result
