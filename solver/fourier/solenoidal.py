"""Unit transverse Fourier coordinates for real, doubly periodic vector fields.

The singleton channel distinguishes a coordinate (...,1,ny,nk) from a pressure
(...,ny,nk). Its origin holds two real means. Never pass it to a scalar irFFT.
"""
from dataclasses import dataclass, field

import numpy as np
import pyfftw
from numba import njit

from .space import ComplexArray, FourierSpace, RealArray, _velocity_band_status


@njit(cache=True)
def _encode(fields: ComplexArray, ex: RealArray, ey: RealArray) -> ComplexArray:
    out = np.empty((len(fields), 1, *ex.shape), np.complex128)
    for f in range(len(fields)):
        for j in range(ex.shape[0]):
            for i in range(ex.shape[1]):
                out[f, 0, j, i] = -1j*(ex[j, i]*fields[f, 0, j, i]+ey[j, i]*fields[f, 1, j, i])
        out[f, 0, 0, 0] = complex(fields[f, 0, 0, 0].real, fields[f, 1, 0, 0].real)
    return out


@njit(cache=True)
def _decode(z: ComplexArray, ex: RealArray, ey: RealArray, out: ComplexArray) -> None:
    for f in range(len(z)):
        for j in range(ex.shape[0]):
            for i in range(ex.shape[1]):
                value = 1j*z[f, 0, j, i]
                out[f, 0, j, i] = ex[j, i]*value
                out[f, 1, j, i] = ey[j, i]*value
        out[f, 0, 0, 0] = z[f, 0, 0, 0].real
        out[f, 1, 0, 0] = z[f, 0, 0, 0].imag


@dataclass(frozen=True, eq=False)
class SolenoidalBasis:
    """q=i(ex,ey) for k!=0. Real linear combinations preserve both means."""

    space: FourierSpace
    inverse_norm: RealArray = field(init=False, repr=False)
    ex: RealArray = field(init=False, repr=False)
    ey: RealArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        norm = np.sqrt(self.space.inverse_k2)
        for key, a in (('inverse_norm', norm), ('ex', -self.space.ky*norm), ('ey', self.space.kx*norm)):
            a.flags.writeable = False
            object.__setattr__(self, key, a)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (1, *self.space.spectral_shape)

    def _fields(self, full: ComplexArray) -> ComplexArray:
        a = np.asarray(full, dtype=np.complex128)
        if a.shape[-3:] != (2, *self.space.spectral_shape):
            raise ValueError('Expected vector spectra ending in (2,ny,nx//2+1)')
        for block in a.reshape(-1, *a.shape[-3:]):
            self.space.check_velocity(block)
        return a

    def compress(self, full: ComplexArray, *, tolerance: float = 1e-10) -> ComplexArray:
        """Encode a solenoidal state. A general force must use split_load instead."""
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Expected finite positive divergence tolerance')
        a = self._fields(full)
        for block in a.reshape(-1, *a.shape[-3:]):
            div = self.space.divergence(block)
            # The weighted l1 bound avoids an extra FFT for roundoff-sized divergence.
            bound = np.sum(self.space.weights*np.abs(div))
            if not np.isfinite(bound) or (bound > tolerance and
                    np.max(np.abs(self.space.to_physical(div))) > tolerance*(1+np.max(np.abs(block)))):
                raise ValueError('Expected a divergence free vector field')
        return self._encode(a)

    def _encode(self, a: ComplexArray) -> ComplexArray:
        if a.shape[-3:] != (2, *self.space.spectral_shape):
            raise ValueError('Expected a Cartesian spectral load')
        values = _encode(a.reshape(-1, *a.shape[-3:]), self.ex, self.ey)
        return values.reshape(*a.shape[:-3], *self.shape)

    def split_load(self, full: ComplexArray) -> tuple[ComplexArray, ComplexArray]:
        """Return c,p with F=q c + grad(p), p of zero mean."""
        a = self._fields(full)
        return self._encode(a), -self.space.divergence(a)*self.space.inverse_k2

    def check(self, z: ComplexArray) -> ComplexArray:
        a = np.asarray(z, dtype=np.complex128)
        if a.shape[-3:] != self.shape:
            raise ValueError('Expected coordinates ending in (1,ny,nx//2+1)')
        for block in a.reshape(-1, *self.shape):
            status = _velocity_band_status(block, self.space.mask)
            if status == 1:
                raise ValueError('Expected finite Fourier coordinates')
            if status == 2:
                raise ValueError('Coordinates outside the strict 2/3 band')
        self._check_real(a)
        return a

    @staticmethod
    def _check_real(z: ComplexArray) -> None:
        # Exclude the packed origin. Any Nyquist line is zero by the strict mask.
        for block in z.reshape(-1, *z.shape[-3:]):
            edge = block[0, 1:, 0]
            error = np.max(np.abs(edge-edge[::-1].conj()))
            if error > 1e-12 and error > 1e-12*(1+np.max(np.abs(block))):
                raise ValueError('Coordinates do not represent a real periodic velocity')

    def expand(self, z: ComplexArray) -> ComplexArray:
        return self._expand(self.check(z))

    def _expand(self, z: ComplexArray) -> ComplexArray:
        """Decode trusted stage coordinates into an expendable FFTW input."""
        if z.shape[-3:] != self.shape:
            raise ValueError('Expected transverse coordinates')
        out = pyfftw.empty_aligned((*z.shape[:-3], 2, *self.space.spectral_shape), dtype=np.complex128)
        _decode(z.reshape(-1, *self.shape), self.ex, self.ey, out.reshape(-1, *out.shape[-3:]))
        return out
