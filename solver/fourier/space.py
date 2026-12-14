"""Collocated doubly periodic space, forward-normalized real FFT and strict 2/3 band.

Physical arrays end in (ny,nx); spectral arrays end in (ny,nx//2+1).
Cartesian vectors have two components. SolenoidalBasis owns the coordinate codec. There are no
duplicated periodic endpoints. Public transformations always allocate new arrays.
"""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ._fftw import FFTWTransforms

FOURIER_METADATA = MappingProxyType({
    'discretization': 'fourier_solenoidal',
    'coefficient_layout': 'transverse_complex_v1',
})

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@njit(cache=True)
def _velocity_band_status(array: ComplexArray, mask: NDArray[np.bool_]) -> int:
    outside_band = False
    for c in range(array.shape[0]):
        for j in range(array.shape[1]):
            for i in range(array.shape[2]):
                z = array[c, j, i]
                if not (np.isfinite(z.real) and np.isfinite(z.imag)):
                    return 1
                if not mask[j, i] and z != 0.:
                    outside_band = True
    return 2 if outside_band else 0


@dataclass(frozen=True)
class FourierSpace:
    nx: int
    ny: int
    lx: float = 2*np.pi
    ly: float = 2*np.pi
    fft_workers: int = field(default=1, kw_only=True)
    _fftw: FFTWTransforms = field(init=False, repr=False, compare=False)
    x: RealArray = field(init=False, repr=False)
    y: RealArray = field(init=False, repr=False)
    kx: RealArray = field(init=False, repr=False)
    ky: RealArray = field(init=False, repr=False)
    k2: RealArray = field(init=False, repr=False)
    inverse_k2: RealArray = field(init=False, repr=False)
    weights: RealArray = field(init=False, repr=False)
    mask: NDArray[np.bool_] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.nx) is not int or type(self.ny) is not int or min(self.nx, self.ny) < 4:
            raise ValueError('Fourier grid dimensions must be integers >= 4')
        if not np.isfinite([self.lx, self.ly]).all() or min(self.lx, self.ly) <= 0:
            raise ValueError('Domain lengths must be finite and positive')
        if type(self.fft_workers) is not int or self.fft_workers < 1:
            raise ValueError('fft_workers must be a positive integer')
        object.__setattr__(self, '_fftw', FFTWTransforms(self.shape, self.fft_workers))
        x, y = np.meshgrid(np.arange(self.nx)*self.lx/self.nx,
                           np.arange(self.ny)*self.ly/self.ny)
        mx = np.arange(self.nx//2+1, dtype=float)[None, :]
        my = np.rint(np.fft.fftfreq(self.ny)*self.ny)[:, None]
        kx = np.broadcast_to(2*np.pi*mx/self.lx, self.spectral_shape).copy()
        ky = np.broadcast_to(2*np.pi*my/self.ly, self.spectral_shape).copy()
        k2 = kx*kx+ky*ky
        inverse = np.zeros_like(k2)
        np.divide(1., k2, out=inverse, where=k2 > 0)
        weights = np.full(self.spectral_shape, 2.)
        weights[:, 0] = 1.
        if self.nx % 2 == 0:
            weights[:, -1] = 1.
        mask = (mx < self.nx/3) & (np.abs(my) < self.ny/3)
        for name, value in (('x', x), ('y', y), ('kx', kx), ('ky', ky),
                            ('k2', k2), ('inverse_k2', inverse),
                            ('weights', weights), ('mask', mask)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    @property
    def spectral_shape(self) -> tuple[int, int]:
        return self.ny, self.nx//2+1

    @property
    def area(self) -> float:
        return self.lx*self.ly

    def metadata(self) -> dict[str, Any]:
        xmax = int(np.ceil(self.nx/3)-1)
        ymax = int(np.ceil(self.ny/3)-1)
        return {'boundary': 'periodic_xy', **FOURIER_METADATA,
                'field_layout': 'collocated_yx', 'fft_norm': 'forward',
                'dealias': 'strict_2_3', 'retained_mx': [-xmax, xmax],
                'retained_my': [-ymax, ymax],
                'retained_full_modes': (2*xmax+1)*(2*ymax+1),
                'retained_half_modes': int(np.count_nonzero(self.mask))}

    def to_spectral(self, values: RealArray, *, filter: bool = True) -> ComplexArray:
        transformed = self._forward(values, normalize=True)
        if filter:
            transformed *= self.mask
        return transformed

    def _forward(self, values: RealArray, *, normalize: bool) -> ComplexArray:
        """Validate samples; private callers may fuse the forward normalization."""
        array = np.asarray(values)
        if array.shape[-2:] != self.shape or np.iscomplexobj(array) or not np.isfinite(array).all():
            raise ValueError('Expected finite real periodic samples ending in (ny,nx)')
        return self._fftw.transform(array, inverse=False, normalize_forward=normalize)

    def to_physical(self, coefficients: ComplexArray) -> RealArray:
        array = np.asarray(coefficients)
        return self._to_physical(array, overwrite=False)

    def _to_physical(self, array: ComplexArray, *, overwrite: bool) -> RealArray:
        if array.shape[-2:] != self.spectral_shape or not np.isfinite(array).all():
            raise ValueError('Invalid Fourier coefficients')
        return self._fftw.transform(array, inverse=True, overwrite=overwrite)

    def velocity(self, u: RealArray, v: RealArray, *, project: bool = True) -> ComplexArray:
        result = self.to_spectral(np.stack([u, v]))
        return self.project(result) if project else result

    def check_velocity(self, coefficients: ComplexArray) -> ComplexArray:
        """Validate the retained real-field representation, without silently truncating."""
        array = np.asarray(coefficients, dtype=complex)
        if array.shape != (2, *self.spectral_shape):
            raise ValueError('Expected finite spectral velocity of shape (2,ny,nx//2+1)')
        status = _velocity_band_status(array, self.mask)
        if status == 1:
            raise ValueError('Expected finite spectral velocity of shape (2,ny,nx//2+1)')
        if status == 2:
            raise ValueError('Velocity/load contains modes outside the strict 2/3 band')
        self._check_real_velocity(array)
        return array

    def _check_real_velocity(self, array: ComplexArray) -> None:
        # On kx=0 the y coefficients must pair with their complex conjugates.
        mirror = (-np.arange(self.ny)) % self.ny
        discrepancy = array[:, :, 0]-np.conj(array[:, mirror, 0])
        error = np.max(np.abs(discrepancy))
        if error > 1e-12 and error > 1e-12*(1+np.max(np.abs(array))):
            raise ValueError('Coefficients do not represent a real periodic velocity')

    def project(self, velocity: ComplexArray) -> ComplexArray:
        dot = self.kx*velocity[..., 0, :, :]+self.ky*velocity[..., 1, :, :]
        return velocity-self.gradient(-1j*dot*self.inverse_k2)

    def gradient(self, pressure: ComplexArray) -> ComplexArray:
        return np.stack([1j*self.kx*pressure, 1j*self.ky*pressure], axis=-3)

    def divergence(self, velocity: ComplexArray) -> ComplexArray:
        return 1j*(self.kx*velocity[..., 0, :, :]+self.ky*velocity[..., 1, :, :])

    def inner(self, left: ComplexArray, right: ComplexArray) -> float:
        """Real L2 pairing, including conjugation, half-spectrum multiplicity and area."""
        if left.shape != right.shape:
            raise ValueError('Cannot pair different Fourier layouts')
        return float(self.area*np.sum(self.weights*np.real(np.conj(left)*right)))
