"""Resident FP64 transforms, periodic operators, and shifted Fourier solves."""
from __future__ import annotations

import cupy as cp
import numpy as np
from cupyx.scipy.fft import irfft2

from solver.fourier.space import FourierSpace

from ._reductions import inner as parseval_inner
from ._reductions import physical_absmax


_FILTER = cp.ElementwiseKernel(
    'complex128 z, bool retained', 'complex128 out',
    'out = retained ? z : complex<double>(0., 0.);', 'fourier_filter',
)
_BAND_STATUS = cp.ReductionKernel(
    'complex128 z, bool retained', 'int32 out',
    '!(isfinite(z.real()) && isfinite(z.imag())) ? 1 : '
    '(!retained && (z.real() != 0. || z.imag() != 0.) ? 2 : 0)',
    'a | b', 'out = a', '0', 'fourier_band_status',
)
_MODE_MAX = cp.ReductionKernel(
    'complex128 z', 'float64 out', 'hypot(z.real(), z.imag())',
    'fmax(a, b)', 'out = a', '0', 'fourier_mode_max',
)
_PAIR_ERROR = cp.ReductionKernel(
    'complex128 z, complex128 mirror', 'float64 out',
    'hypot(z.real() - mirror.real(), z.imag() + mirror.imag())',
    'fmax(a, b)', 'out = a', '0', 'fourier_pair_error',
)
_GRADIENT = cp.ElementwiseKernel(
    'complex128 p, float64 kx, float64 ky', 'complex128 gx, complex128 gy',
    '''gx = complex<double>(-kx * p.imag(), kx * p.real());
       gy = complex<double>(-ky * p.imag(), ky * p.real());''', 'fourier_gradient',
)
_DIVERGENCE = cp.ElementwiseKernel(
    'complex128 u, complex128 v, float64 kx, float64 ky', 'complex128 out',
    '''const auto dot = kx * u + ky * v;
       out = complex<double>(-dot.imag(), dot.real());''', 'fourier_divergence',
    options=('--fmad=false',),
)
_ENCODE = cp.ElementwiseKernel(
    'complex128 x, complex128 y, float64 kx, float64 ky, float64 inv2', 'complex128 z',
    """const auto t = (kx*y-ky*x)*sqrt(inv2);
       z = inv2 == 0. ? complex<double>(x.real(), y.real()) : complex<double>(t.imag(), -t.real());""",
    'fourier_encode', options=('--fmad=false',),
)
_DECODE = cp.ElementwiseKernel(
    'complex128 z, float64 kx, float64 ky, float64 inv2', 'complex128 x, complex128 y',
    """const complex<double> iz(-z.imag(), z.real());
       x = inv2 == 0. ? complex<double>(z.real(), 0.) : (-ky*sqrt(inv2))*iz;
       y = inv2 == 0. ? complex<double>(z.imag(), 0.) : ( kx*sqrt(inv2))*iz;""",
    'fourier_decode', options=('--fmad=false',),
)
_TRANSVERSE_DIVERGENCE = cp.ElementwiseKernel(
    'complex128 z, float64 kx, float64 ky, float64 inv2', 'complex128 out',
    """const complex<double> iz(-z.imag(), z.real());
       const auto x = (-ky*sqrt(inv2))*iz;
       const auto y = ( kx*sqrt(inv2))*iz;
       const auto dot = kx*x+ky*y;
       out = complex<double>(-dot.imag(), dot.real());""",
    'fourier_transverse_divergence', options=('--fmad=false',),
)
_STOKES = cp.ElementwiseKernel(
    'complex128 u, complex128 v, float64 kx, float64 ky, float64 inverse, '
    'bool retained, float64 damping, float64 mass, float64 viscosity',
    'complex128 z, complex128 p',
    """const complex<double> zero(0., 0.);
       const bool mean = kx == 0. && ky == 0.;
       if (!retained || (mean && mass == 0.)) {
           z = p = zero;
       } else {
           const double diagonal = mass + viscosity * damping;
           if (mean) {
               p = zero;
               z = complex<double>(u.real()/diagonal, v.real()/diagonal);
           } else {
               const auto longitudinal = (kx*u+ky*v)*inverse;
               p = complex<double>(longitudinal.imag(), -longitudinal.real());
               const auto t = (kx*v-ky*u)*sqrt(inverse);
               z = complex<double>(t.imag()/diagonal, -t.real()/diagonal);
           }
       }""", 'fourier_stokes_response', options=('--fmad=false',),
)
_SHIFTED = cp.ElementwiseKernel(
    'complex128 rhs, bool retained, float64 damping, float64 mass, float64 viscosity',
    'complex128 out',
    '''if (retained) {
           const double diagonal = mass + viscosity * damping;
           out = complex<double>(rhs.real() / diagonal, rhs.imag() / diagonal);
       } else {
           out = complex<double>(0., 0.);
       }''', 'fourier_shifted_response', options=('--fmad=false',),
)


class Operators:
    def __init__(self, space: FourierSpace) -> None:
        self.space = space
        self.inverse_size = 1./(space.nx*space.ny)
        self.kx = cp.asarray(space.kx[:1])
        self.ky = cp.asarray(space.ky[:, :1])
        self.k2 = cp.asarray(space.k2)
        self.inverse_k2 = cp.asarray(space.inverse_k2)
        self.mask = cp.asarray(space.mask)
        self._mirror = cp.asarray(-np.arange(space.ny) % space.ny)

    def to_spectral(self, values: cp.ndarray) -> cp.ndarray:
        z = cp.fft.rfft2(values, norm='forward')
        _FILTER(z, self.mask, z)
        return z

    def to_physical(self, z: cp.ndarray, *, overwrite: bool = False) -> cp.ndarray:
        """Use destructive C2R only for scratch that the caller will not read again."""
        return irfft2(z, s=self.space.shape, norm='forward', overwrite_x=overwrite)

    def validate(self, z: cp.ndarray, *, coordinates: bool = False) -> None:
        """Validate each vector field, including the conjugate pairs on kx=0."""
        status = _BAND_STATUS(z, self.mask)
        # Two real means share the complex origin in a coordinate field.
        if coordinates:
            column = z[..., 1:, 0]
            mirror = column[..., ::-1]
        else:
            column = z[..., 0]
            mirror = column[..., self._mirror]
        error = _PAIR_ERROR(column, mirror, axis=(-2, -1))
        scale = _MODE_MAX(z, axis=(-3, -2, -1))
        # The CPU tolerance scales with both components, separately for each field.
        status = int(status | (4 * cp.any(error > 1e-12 * (1. + scale))))
        if status & 1:
            raise ValueError('Expected finite spectral velocity coefficients')
        if status & 2:
            raise ValueError('Velocity/load contains modes outside the strict 2/3 band')
        if status & 4:
            raise ValueError('Coefficients do not represent a real periodic velocity')

    def encode(self, full: cp.ndarray) -> cp.ndarray:
        z = _ENCODE(full[..., 0, :, :], full[..., 1, :, :], self.kx, self.ky, self.inverse_k2)
        return z[..., None, :, :]

    def compress(self, full: cp.ndarray, tolerance: float) -> cp.ndarray:
        self.validate(full)
        div = self.physical_max(self.divergence(full), overwrite=True)
        scale = _MODE_MAX(full, axis=(-3, -2, -1))
        if not bool(cp.all(cp.isfinite(div) & (div <= tolerance*(1+scale)))):
            raise ValueError('Expected divergence free Fourier fields')
        return self.encode(full)

    def expand(self, z: cp.ndarray, *, out: cp.ndarray | None = None) -> cp.ndarray:
        width = z.shape[-1]
        full = out if out is not None else cp.empty((*z.shape[:-3], 2, *z.shape[-2:]), dtype=cp.complex128)
        _DECODE(z[..., 0, :, :], self.kx[:, :width], self.ky, self.inverse_k2[:, :width],
                full[..., 0, :, :], full[..., 1, :, :])
        return full

    def coordinate_divergence(self, z: cp.ndarray) -> cp.ndarray:
        return _TRANSVERSE_DIVERGENCE(z[..., 0, :, :], self.kx, self.ky, self.inverse_k2)

    def inner(self, a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
        if a.shape != b.shape:
            raise ValueError('Cannot pair different Fourier layouts')
        return parseval_inner(a, b, self.space.nx, self.space.area)

    def gradient(self, p: cp.ndarray) -> cp.ndarray:
        result = cp.empty((*p.shape[:-2], 2, *p.shape[-2:]), dtype=cp.complex128)
        _GRADIENT(p, self.kx, self.ky, result[..., 0, :, :], result[..., 1, :, :])
        return result

    def divergence(self, z: cp.ndarray) -> cp.ndarray:
        return _DIVERGENCE(z[..., 0, :, :], z[..., 1, :, :], self.kx, self.ky)

    def physical_max(self, z: cp.ndarray, *, overwrite: bool = False) -> cp.ndarray:
        return physical_absmax(self.to_physical(z, overwrite=overwrite))

    def response(self, rhs: cp.ndarray, damping: cp.ndarray, *, mass: float, viscosity: float,
                 is_mhd: bool) -> tuple[cp.ndarray, cp.ndarray]:
        if is_mhd:
            # MHD loads are transverse coordinates. There is no pressure block.
            velocity = _SHIFTED(rhs, self.mask, damping, mass, viscosity)
            return velocity, cp.empty((rhs.shape[0], 0), dtype=cp.complex128)

        velocity = cp.empty((rhs.shape[0], 1, *self.space.spectral_shape), dtype=cp.complex128)
        pressure = cp.empty((rhs.shape[0], *self.space.spectral_shape), dtype=cp.complex128)
        _STOKES(rhs[:, 0], rhs[:, 1], self.kx, self.ky, self.inverse_k2, self.mask,
                damping, mass, viscosity, velocity[:, 0], pressure)
        return velocity, pressure
