"""Optional Legendre fast diagonalization with the true pressure Schur action.

One-dimensional generalized eigenspaces are independent of stage coefficients.
The pressure mass-Schur/mass combination is a preconditioner only; CG acts on
B H^{-1} B^T, and SpectralStokes retains all per-column equation checks.
"""
from collections.abc import Callable
from functools import partial
from typing import Any, cast

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray
from scipy.linalg import eigh, cho_solve_banded
from scipy.sparse.linalg import LinearOperator, cg, splu

from . import basis
from .assembly import Array, Space
from .mass import TensorMass
from .stokes import SpectralStokes
from ._velocity_bands import VelocityBands


# Below this size, the extra small GEMM calls cost more than they save.
_PARITY_MIN_SIZE = 128
_COARSE_MIN_SIZE = 512
_COARSE_SIZE = 96
_MIXED_MIN_SIZE = 512
_MIXED_RTOL = 1e-3
_MIXED_CORRECTIONS = 3
_BANDED_VELOCITY_MIN_SIZE = 512


def _parity_inverse(values: np.ndarray, qx: tuple[np.ndarray, ...], qy: tuple[np.ndarray, ...],
                    diagonal: np.ndarray, *, omit_constant: bool, reciprocal: bool) -> np.ndarray:
    """Apply the two parity blocks per axis in the precision of the input arrays."""
    mid = qx[0].shape[0]
    parts = (slice(None, mid), slice(mid, None))
    scratch = np.empty_like(values)
    transformed = np.empty_like(values)
    for part, q in zip(parts, qx):
        np.matmul(q.T, values[:, part, :], out=scratch[:, part, :])
    for part, q in zip(parts, qy):
        np.matmul(scratch[:, :, part], q, out=transformed[:, :, part])
    if omit_constant:
        transformed[:, 0, 0] = 0.
    if reciprocal:
        transformed *= diagonal
    else:
        transformed /= diagonal
    for part, q in zip(parts, qx):
        np.matmul(q, transformed[:, part, :], out=scratch[:, part, :])
    for part, q in zip(parts, qy):
        np.matmul(scratch[:, :, part], q.T, out=transformed[:, :, part])
    return transformed.reshape(-1)


def _eigenbasis(a: Array, b: Array, parity: bool) -> tuple[Array, tuple[Array, ...]]:
    if not parity:
        values, vectors = eigh(a, b)
        return values, (vectors,)
    # Both 1D forms preserve Legendre parity. Keep even modes first, including the gauge.
    even, odd = slice(None, None, 2), slice(1, None, 2)
    le, qe = eigh(a[even, even], b[even, even])
    lo, qo = eigh(a[odd, odd], b[odd, odd])
    return np.concatenate((le, lo)), (qe, qo)


class _TensorInverse:
    def __init__(self, space: Space, parity: bool) -> None:
        self.size = space.size
        mass = basis.mass_reference(self.size)
        stiffness = basis.stiffness_reference(self.size)
        lx, self.qx = _eigenbasis(stiffness*basis.stiffness_scale(space.lx),
                                  mass*basis.mass_scale(space.lx), parity)
        self.ly, self.qy = _eigenbasis(stiffness*basis.stiffness_scale(space.ly),
                                       mass*basis.mass_scale(space.ly), parity)
        self.eigenvalues = lx[:, None]+self.ly[None, :]

    def apply(self, loads: Array, denominator: Array, *, omit_constant: bool = False) -> Array:
        values = loads.reshape(-1, self.size, self.size)
        if len(self.qx) == 1:
            qx, qy = self.qx[0], self.qy[0]
            transformed = qx.T @ values @ qy
            if omit_constant:
                transformed[:, 0, 0] = 0.
            transformed /= denominator
            return (qx @ transformed @ qy.T).reshape(-1)

        # Inputs are already packed in parity order, so each GEMM uses a view.
        return _parity_inverse(values.astype(np.result_type(values.dtype, np.float64), copy=False),
                               self.qx, self.qy, denominator, omit_constant=omit_constant,
                               reciprocal=False)


class _MassSchurInverse(_TensorInverse):
    """Exact inverse of B Mv^{-1} B^T on the mean-zero pressure space.

    For D=D1 and P=pressure/velocity cross mass, the two 1D pairs are
    A=D M^{-1} D^T, C=P M^{-1} P^T. The full operator is
    Ax kron Cy + Cx kron Ay. Only the tensor constant mode is singular.
    """
    def __init__(self, space: Space, parity: bool) -> None:
        self.size = space.size
        factors = TensorMass(space)
        d = basis.divergence_reference(self.size)
        eigenvalues, eigenvectors = [], []
        for length, factor in ((space.lx, factors.x), (space.ly, factors.y)):
            p = basis.projection_reference(self.size)*basis.mass_scale(length)
            a = d @ cho_solve_banded((factor, True), d.T)
            c = p @ cho_solve_banded((factor, True), p.T)
            values, vectors = _eigenbasis((a+a.T)*.5, (c+c.T)*.5, parity)
            values[0] = 0.
            eigenvalues.append(values)
            eigenvectors.append(vectors)
        self.qx, self.qy = eigenvectors
        self.denominator = eigenvalues[0][:, None]+eigenvalues[1][None, :]
        self.denominator[0, 0] = 1.  # The corresponding transformed load is zero.


@njit(cache=True)
def _parity_divergence(velocity: Array, previous: NDArray[np.intp],
                       wx: Array, wy: Array, mid: int) -> Array:
    """Apply B in even-then-odd order, without the constant pressure row."""
    n = wx.size
    u = velocity[:n*n].reshape(n, n)
    v = velocity[n*n:].reshape(n, n)
    out = np.empty(n*n-1, dtype=velocity.dtype)
    for i in range(n):
        ip = previous[i]
        for j in range(1 if i == 0 else 0, n):
            jp = previous[j]
            x = 0.
            y = 0.
            if ip >= 0:
                x = u[ip, j]
                if j != 0 and j != mid:
                    x -= u[ip, j-1]
            if jp >= 0:
                y = v[i, jp]
                if i != 0 and i != mid:
                    y -= v[i-1, jp]
            out[i*n+j-1] = wy[j]*x + wx[i]*y
    return out


@njit(cache=True)
def _parity_divergence_transpose(pressure: Array, following: NDArray[np.intp],
                                 wx: Array, wy: Array, mid: int) -> Array:
    """Apply B^T. Derivative indices never read the omitted constant mode."""
    n = wx.size
    out = np.empty(2*n*n, dtype=pressure.dtype)
    u = out[:n*n].reshape(n, n)
    v = out[n*n:].reshape(n, n)
    for i in range(n):
        iq = following[i]
        for j in range(n):
            jq = following[j]
            x = 0.
            y = 0.
            if iq >= 0:
                x = wy[j]*pressure[iq*n+j-1]
                if j != mid-1 and j != n-1:
                    x -= wy[j+1]*pressure[iq*n+j]
            if jq >= 0:
                y = wx[i]*pressure[i*n+jq-1]
                if i != mid-1 and i != n-1:
                    y -= wx[i+1]*pressure[(i+1)*n+jq-1]
            u[i, j] = x
            v[i, j] = y
    return out


class _SinglePrecisionBasis:
    def __init__(self, modes: _TensorInverse) -> None:
        self.size = modes.size
        self.qx = tuple(q.astype(np.float32, order='F') for q in modes.qx)
        self.qy = tuple(q.astype(np.float32, order='F') for q in modes.qy)

    def apply(self, load: NDArray[np.float32], reciprocal: NDArray[np.float32],
              *, omit_constant: bool = False) -> NDArray[np.float32]:
        values = load.reshape(-1, self.size, self.size)
        return _parity_inverse(values, self.qx, self.qy, reciprocal,
                               omit_constant=omit_constant, reciprocal=True)


class _SinglePrecisionSchur:
    """Cheap defect corrections only; the fine double-precision equation certifies them."""
    def __init__(self, backend: "TensorStokes", modes: tuple[_SinglePrecisionBasis, _SinglePrecisionBasis],
                 mass: float, viscosity: float, denominator: Array | None,
                 banded_schur: Callable[[NDArray[np.float32]], NDArray[np.float32]] | None) -> None:
        velocity_modes, pressure_modes = modes
        self.backend = backend
        # The large-grid modal stencils return the input dtype in both precisions.
        stencil = Callable[[NDArray[np.float32]], NDArray[np.float32]]
        divergence = cast(stencil, backend._divergence)
        transpose = cast(stencil, backend._divergence_transpose)
        with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
            velocity_diagonal = (1./denominator).astype(np.float32) if denominator is not None else None
            pressure_diagonal = (1./backend._pressure_inverse.denominator).astype(np.float32)
            pressure_mass = (viscosity/backend.pressure_mass[1:]).astype(np.float32)
            mass32 = np.float32(mass)
        self.usable = (np.isfinite(mass32) and mass32 > 0. and
                       all(np.isfinite(x).all() and np.min(x) > 0.
                           for x in (velocity_diagonal, pressure_diagonal, pressure_mass)
                           if x is not None))

        def schur(pressure: NDArray[np.float32]) -> NDArray[np.float32]:
            assert velocity_diagonal is not None
            return divergence(velocity_modes.apply(transpose(pressure), velocity_diagonal))

        def precondition(residual: NDArray[np.float32]) -> NDArray[np.float32]:
            full = np.empty(residual.size+1, dtype=np.float32)
            full[0], full[1:] = 0., residual
            out = pressure_modes.apply(full, pressure_diagonal, omit_constant=True)[1:]
            out *= mass32
            out += pressure_mass*residual
            return out

        shape = (backend.pressure_dofs, backend.pressure_dofs)
        self.operator = LinearOperator(shape, matvec=banded_schur or schur, dtype=np.float32)
        self.preconditioner = LinearOperator(shape, matvec=precondition, dtype=np.float32)

    def refine(self, recover: Callable[[Array], Array], rhs: Array,
               prediction: tuple[Array, Array, float] | None
               ) -> tuple[tuple[Array, Array, float] | None, Array | None]:
        if not self.usable or rhs.dtype != np.float64:
            return prediction, None
        initial_norm = float(np.linalg.norm(rhs))
        if not (np.isfinite(initial_norm) and initial_norm > 0.):
            return prediction, None
        if prediction is None:
            seed, residual, atol = None, rhs, self.backend.krylov_tolerance*initial_norm
            norm = initial_norm
        else:
            seed, residual, atol = prediction
            norm = float(np.linalg.norm(residual))
        for _ in range(_MIXED_CORRECTIONS):
            if norm <= atol:
                break
            iterations = 0

            def count(_pressure: NDArray[np.float32]) -> None:
                nonlocal iterations
                iterations += 1

            # Normalize first so the single-precision norm can neither underflow nor overflow.
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                delta, _ = cg(self.operator, (residual/norm).astype(np.float32),
                              M=self.preconditioner, rtol=_MIXED_RTOL, atol=0.,
                              maxiter=min(45, self.backend.max_iterations), callback=count)
            self.backend.refinement_iterations += iterations
            candidate = delta.astype(np.float64)
            candidate *= norm
            if seed is not None:
                candidate += seed
            if not np.isfinite(candidate).all():
                break
            correction = recover(candidate)
            defect = rhs-self.backend._divergence(correction)
            new_norm = float(np.linalg.norm(defect))
            if not new_norm < .1*norm:
                break
            seed, residual, norm = candidate, defect, new_norm
            if norm <= atol:
                # This correction has already passed the original full Schur residual check.
                return (seed, residual, atol), correction
        return ((seed, residual, atol) if seed is not None else prediction), None


class _ShiftedFactor:
    def __init__(self, backend: "TensorStokes", mass: float, viscosity: float) -> None:
        self.backend = backend
        self.shift = (mass, viscosity)
        self.coarse = backend._coarse
        self.coarse_lu: Any = None
        self.velocity_size = 2*backend.space.velocity_dofs
        modes = backend._velocity_inverse
        denominator: Array | None = None
        divergence = backend._divergence
        transpose = backend._divergence_transpose
        bands = backend._velocity_bands
        banded = bands.factor(mass, viscosity) if bands is not None else None

        def full_denominator() -> Array:
            nonlocal denominator
            if denominator is None:
                denominator = mass+viscosity*modes.eigenvalues
            return denominator

        def inverse(load: Array) -> Array:
            backend.helmholtz_applications += 2  # Both velocity components.
            if banded is not None and load.dtype == np.float64:
                return banded.apply(load)
            return modes.apply(load, full_denominator())
        single = backend._single_precision
        self.refiner = None
        if single is not None and mass and viscosity:
            schur32 = banded.schur32() if banded is not None else None
            self.refiner = _SinglePrecisionSchur(
                backend, single, mass, viscosity, full_denominator() if schur32 is None else None, schur32)

        def recover(pressure: Array) -> Array:
            return inverse(transpose(pressure))

        def schur(pressure: Array) -> Array:
            return divergence(recover(pressure))

        def precondition(pressure: Array) -> Array:
            out = viscosity*pressure
            out /= backend.pressure_mass[1:]
            if mass:
                full = np.empty(pressure.size+1)
                full[0], full[1:] = 0., pressure
                preconditioner = backend._pressure_inverse
                result = preconditioner.apply(full, preconditioner.denominator, omit_constant=True)
                out += mass*result[1:]
            return out

        self.inverse = inverse
        self.recover = recover
        shape = (backend.pressure_dofs, backend.pressure_dofs)
        self.operator = LinearOperator(shape, matvec=schur, dtype=np.float64)
        self.preconditioner = LinearOperator(shape, matvec=precondition, dtype=np.float64)

    def _pressure_seed(self, rhs: Array) -> tuple[Array, Array, float] | None:
        """Try a low-mode Schur solution, measured against the true fine operator."""
        if self.coarse is None or rhs.dtype != np.float64:
            return None
        coarse, indices = self.coarse
        small_rhs = rhs[indices]
        norm = float(np.linalg.norm(rhs))
        if not np.isfinite(norm) or not np.linalg.norm(small_rhs) > .5*norm:
            return None
        # The coarse saddle system with zero momentum load solves S_c p = small_rhs.
        first_pressure = 2*coarse.space.velocity_dofs
        load = np.zeros(first_pressure + small_rhs.size)
        load[first_pressure:] = small_rhs
        try:
            if self.coarse_lu is None:
                self.coarse_lu = splu(coarse._assemble_shifted(*self.shift))
            solution = self.coarse_lu.solve(load)
        except RuntimeError:
            self.coarse = None
            return None
        seed = np.zeros_like(rhs)
        seed[indices] = solution[first_pressure:]
        residual = self.operator @ seed
        norm2 = float(residual @ residual)
        if not np.isfinite(norm2) or norm2 <= 0.:
            return None
        scale = float(residual @ rhs)/norm2
        residual *= -scale
        residual += rhs
        if not np.linalg.norm(residual) < .8*norm:
            return None
        seed *= scale
        return seed, residual, self.backend.krylov_tolerance*norm

    def solve(self, loads: Array) -> Array:
        backend, split = self.backend, self.velocity_size
        divergence = backend._divergence
        velocity_order, pressure_order = backend._velocity_order, backend._pressure_order
        solutions = np.empty_like(loads)
        for index in range(loads.shape[1]):
            velocity = self.inverse(loads[:split, index][velocity_order])
            iterations = 0
            def count(_pressure: Array) -> None:
                nonlocal iterations
                iterations += 1
            if backend.pressure_dofs:
                rhs = loads[split:, index][pressure_order]-divergence(velocity)
                correction = None
                prediction = self._pressure_seed(rhs)
                if self.refiner is not None:
                    prediction, correction = self.refiner.refine(self.recover, rhs, prediction)
                if prediction is not None:
                    seed, defect, atol = prediction
                    if correction is not None:
                        pressure, info = seed, 0
                    else:
                        pressure, info = cg(self.operator, defect, M=self.preconditioner,
                                            rtol=0., atol=atol, maxiter=backend.max_iterations, callback=count)
                        if info == 0:
                            pressure += seed
                            if np.isfinite(pressure).all():
                                recovered = self.recover(pressure)
                                residual = divergence(recovered)
                                residual -= rhs
                                if np.linalg.norm(residual) <= atol:
                                    correction = recovered
                if correction is None:
                    pressure, info = cg(self.operator, rhs, M=self.preconditioner,
                                        rtol=backend.krylov_tolerance, atol=0.,
                                        maxiter=backend.max_iterations, callback=count)
                backend.total_iterations += iterations
                backend.schur_rhs += 1
                if info != 0 or not np.isfinite(pressure).all():
                    raise RuntimeError(f'Spectral Schur CG failed: info={info}, iterations={iterations}')
                velocity += self.recover(pressure) if correction is None else correction
                solutions[split:, index][pressure_order] = pressure
            solutions[:split, index][velocity_order] = velocity
        return solutions


class TensorStokes(SpectralStokes):
    """Same weak Stokes equations; reusable tensor inverses and mean-zero pressure CG."""

    def __init__(self, space: Space, *, tolerance: float = 1e-9, cache_size: int = 4,
                 krylov_tolerance: float = 1e-12, max_iterations: int = 200) -> None:
        if not np.isfinite(krylov_tolerance) or krylov_tolerance <= 0 or max_iterations < 1:
            raise ValueError('Invalid spectral Krylov controls')
        super().__init__(space, tolerance=tolerance, cache_size=cache_size)
        n = space.size
        parity = n >= _PARITY_MIN_SIZE
        self._velocity_inverse = _TensorInverse(space, parity)
        self._pressure_inverse = _MassSchurInverse(space, parity)
        self._single_precision = ((_SinglePrecisionBasis(self._velocity_inverse),
                                   _SinglePrecisionBasis(self._pressure_inverse))
                                  if parity and n >= _MIXED_MIN_SIZE else None)
        self._divergence: Callable[[Array], Array]
        self._divergence_transpose: Callable[[Array], Array]
        mx = basis.legendre_mass_diagonal(n)*basis.mass_scale(space.lx)
        my = basis.legendre_mass_diagonal(n)*basis.mass_scale(space.ly)
        self._velocity_order: slice | NDArray[np.intp] = slice(None)
        self._pressure_order: slice | NDArray[np.intp] = slice(None)
        self._coarse: tuple[SpectralStokes, NDArray[np.intp]] | None = None
        self._velocity_bands: VelocityBands | None = None
        if parity:
            indices = np.arange(n)
            order = np.concatenate((indices[::2], indices[1::2]))
            permutation = (n*order[:, None]+order[None, :]).reshape(-1)
            self._velocity_order = np.concatenate((permutation, permutation+n*n))
            self._pressure_order = permutation[1:]-1  # Remove the leading constant mode.
            mx, my = mx[order], my[order]
            packed = np.empty_like(order)
            packed[order] = indices
            # D1 shifts degree by one; the cross mass couples degrees k and k+2.
            # Natural-order sparse blocks still check the original equations.
            previous = np.full(n, -1, dtype=np.intp)
            following = np.full(n, -1, dtype=np.intp)
            previous[packed[1:]] = packed[:-1]
            following[packed[:-1]] = packed[1:]
            if n >= _COARSE_MIN_SIZE:
                coarse_modes = packed[:_COARSE_SIZE]
                coarse_rows = (n*coarse_modes[:, None]+coarse_modes[None, :]).reshape(-1)[1:]-1
                self._coarse = (SpectralStokes(Space(_COARSE_SIZE, space.lx, space.ly)), coarse_rows)
            wx, wy = -2*mx, -2*my
            mid = (n+1)//2
            if n >= _BANDED_VELOCITY_MIN_SIZE:
                self._velocity_bands = VelocityBands(
                    space, self._velocity_inverse.qy, self._velocity_inverse.ly,
                    order, previous, following, mx, my)
            self._divergence = partial(_parity_divergence, previous=previous, wx=wx, wy=wy, mid=mid)
            self._divergence_transpose = partial(_parity_divergence_transpose, following=following,
                                                 wx=wx, wy=wy, mid=mid)
        else:
            divergence = sp.hstack((self.divergence_x[1:], self.divergence_y[1:]), format='csr')
            self._divergence = divergence.dot
            self._divergence_transpose = divergence.T.tocsr().dot
        self.pressure_mass = np.outer(mx, my).reshape(-1)
        self.krylov_tolerance = krylov_tolerance
        self.max_iterations = max_iterations
        self.total_iterations = self.schur_rhs = self.helmholtz_applications = 0
        self.refinement_iterations = 0

    def _system(self, mass: float, viscosity: float) -> Any:
        key = (float(mass), float(viscosity))
        if key not in self.cache:
            if len(self.cache) >= self.cache_size:
                self.cache.popitem(last=False)
            self.cache[key] = (_ShiftedFactor(self, mass, viscosity), None)
        self.cache.move_to_end(key)
        return self.cache[key]
