"""Diagonalize y only; the remaining shifted x problems are tridiagonal by parity."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numba import njit
from numpy.typing import NDArray

from . import basis
from .assembly import Array, Space

Float32 = NDArray[np.float32]


@njit(cache=True, error_model='numpy')
def _factor(diagonal: Array, off_diagonal: Array, stiffness: Array, alpha: Array,
            viscosity: float, mid: int) -> tuple[Array, Array]:
    """One LDL^T per y eigenvalue, stored row-wise for batched substitution."""
    n = diagonal.size
    reciprocal = np.empty((n, n))
    lower = np.empty_like(reciprocal)
    for i in range(n):
        if i == 0 or i == mid:
            for j in range(n):
                lower[i, j] = 0.
                reciprocal[i, j] = 1./(alpha[j]*diagonal[i]+viscosity*stiffness[i])
        else:
            for j in range(n):
                e = alpha[j]*off_diagonal[i-1]
                ell = e*reciprocal[i-1, j]
                lower[i, j] = ell
                reciprocal[i, j] = 1./(alpha[j]*diagonal[i]+viscosity*stiffness[i]-ell*e)
    return reciprocal, lower


@njit(cache=True, fastmath={'contract'})
def _sweep(values: np.ndarray, reciprocal: np.ndarray, lower: np.ndarray, mid: int) -> None:
    _, n, _ = values.shape
    for c in range(values.shape[0]):
        for i in range(1, n):
            if i != mid:
                for j in range(n):
                    values[c, i, j] -= lower[i, j]*values[c, i-1, j]
        for i in range(n-1, -1, -1):
            if i == n-1 or i == mid-1:
                for j in range(n):
                    values[c, i, j] *= reciprocal[i, j]
            else:
                for j in range(n):
                    values[c, i, j] = (values[c, i, j]*reciprocal[i, j]
                                       - lower[i+1, j]*values[c, i+1, j])


@njit(cache=True)
def _lift_x(pressure: Float32, following: NDArray[np.intp], weight: Float32, mid: int) -> Float32:
    """D_x^T (unit shift, -2 absorbed in y) and P_x^T on the two components."""
    n = weight.size
    out = np.empty((2, n, n), dtype=np.float32)
    for i in range(n):
        iq = following[i]
        for j in range(n):
            out[0, i, j] = pressure[iq, j] if iq >= 0 else 0.
            z = weight[i]*pressure[i, j]
            if i != mid-1 and i != n-1:
                z -= weight[i+1]*pressure[i+1, j]
            out[1, i, j] = z
    return out


@njit(cache=True)
def _lower_x(fields: Float32, previous: NDArray[np.intp], weight: Float32, mid: int) -> Float32:
    n = weight.size
    out = np.empty(n*n-1, dtype=np.float32)
    for i in range(n):
        ip = previous[i]
        for j in range(1 if i == 0 else 0, n):
            u = fields[0, ip, j] if ip >= 0 else 0.
            v = fields[1, i, j]
            if i != 0 and i != mid:
                v -= fields[1, i-1, j]
            out[i*n+j-1] = u+weight[i]*v
    return out


class VelocityBands:
    """Shift-independent x bands and y transforms for a parity-packed velocity."""
    def __init__(self, space: Space, qy: tuple[Array, ...], ly: Array, order: NDArray[np.intp],
                 previous: NDArray[np.intp], following: NDArray[np.intp], mx: Array, my: Array) -> None:
        self.mid = qy[0].shape[0]
        self.qy, self.ly = qy, ly
        self.parts = (slice(0, self.mid), slice(self.mid, space.size))
        self.previous, self.following = previous, following
        dyad = basis.legendre_mass_diagonal(space.size+2)*basis.mass_scale(space.lx)
        self.diagonal = dyad[order]+dyad[order+2]
        self.off_diagonal = -dyad[order[1:]]  # Unused at the boundary between parity blocks.
        self.stiffness = (2.*(2*order+3)*basis.stiffness_scale(space.lx)).astype(np.float64, copy=False)
        self.mx = mx.astype(np.float32)
        # Fold P_y Q_y and D_y Q_y into the transforms; both products are sparse row operations.
        cross: list[Float32] = []
        derivative: list[Float32] = []
        for i, part in enumerate(self.parts):
            q = qy[i].copy()
            q[1:] -= qy[i][:-1]
            q *= (-2.*my[part])[:, None]  # Include the x derivative's factor -2 here.
            cross.append(q.astype(np.float32, order='F'))
            other = self.parts[1-i]
            rows = previous[part]
            d = qy[1-i][np.maximum(rows-other.start, 0)]
            d[rows < 0] = 0.
            derivative.append((-2.*d).astype(np.float32, order='F'))
        self.y_maps = cross, derivative

    def factor(self, mass: float, viscosity: float) -> ShiftedVelocityBands | None:
        reciprocal, lower = _factor(self.diagonal, self.off_diagonal, self.stiffness,
                                    mass+viscosity*self.ly, viscosity, self.mid)
        if not _usable(reciprocal, lower):
            return None
        return ShiftedVelocityBands(self, reciprocal, lower)


def _usable(reciprocal: np.ndarray, lower: np.ndarray) -> bool:
    return bool(np.isfinite(reciprocal).all() and np.min(reciprocal) > 0. and np.isfinite(lower).all())


class ShiftedVelocityBands:
    def __init__(self, bands: VelocityBands, reciprocal: Array, lower: Array) -> None:
        self.bands, self.reciprocal, self.lower = bands, reciprocal, lower

    def apply(self, load: Array) -> Array:
        n = self.reciprocal.shape[0]
        values = load.reshape(-1, n, n)
        modes, out = np.empty(values.shape), np.empty(values.shape)
        for part, q in zip(self.bands.parts, self.bands.qy):
            np.matmul(values[:, :, part], q, out=modes[:, :, part])
        _sweep(modes, self.reciprocal, self.lower, self.bands.mid)
        for part, q in zip(self.bands.parts, self.bands.qy):
            np.matmul(modes[:, :, part], q.T, out=out[:, :, part])
        return out.reshape(-1)

    def schur32(self) -> Callable[[Float32], Float32] | None:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            reciprocal = self.reciprocal.astype(np.float32)
            lower = self.lower.astype(np.float32)
        if not _usable(reciprocal, lower):
            return None
        bands = self.bands
        n = reciprocal.shape[0]

        def action(pressure: Float32) -> Float32:
            full = np.empty(n*n, dtype=np.float32)
            full[0], full[1:] = 0., pressure
            fields = _lift_x(full.reshape(n, n), bands.following, bands.mx, bands.mid)
            modes = np.empty_like(fields)
            for c, maps in enumerate(bands.y_maps):
                for i, (source, q) in enumerate(zip(bands.parts, maps)):
                    np.matmul(fields[c, :, source], q, out=modes[c, :, bands.parts[i ^ c]])
            _sweep(modes, reciprocal, lower, bands.mid)
            for c, maps in enumerate(bands.y_maps):
                for i, (target, q) in enumerate(zip(bands.parts, maps)):
                    np.matmul(modes[c, :, bands.parts[i ^ c]], q.T, out=fields[c, :, target])
            return _lower_x(fields, bands.previous, bands.mx, bands.mid)

        return action
