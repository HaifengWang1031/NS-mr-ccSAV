"""FP64 shifted Legendre Stokes with a matrix-free pressure Schur solve."""
from __future__ import annotations

from collections import OrderedDict
from math import isfinite
from typing import NamedTuple

import cupy as cp
import numpy as np

from solver.column_checks import ColumnChecks
from solver.spectral import basis
from solver.spectral.assembly import Array, Space
from solver.spectral.tensor_stokes import _MassSchurInverse, _TensorInverse

from ._helmholtz import Bands, Helmholtz, MassInverse
from ._krylov import pcg, row_dot

_BAND_MIN_SIZE = 64
_BAND_PARITY_MIN_SIZE = 384
_REFINE_MIN_SIZE = 192
_MASS_SWEEP_MIN_SIZE = 512
_REFINE_RTOL = 1e-4
_REFINE_STEPS = 3


class _Shift(NamedTuple):
    exact: cp.ndarray | Bands | None
    approximate: cp.ndarray | None


class _SingleBasis(NamedTuple):
    vqx: cp.ndarray
    vqy: cp.ndarray
    pqx: cp.ndarray
    pqy: cp.ndarray
    px: cp.ndarray
    py: cp.ndarray
    weight: cp.ndarray
    inverse_pressure_mass: cp.ndarray


_PRECONDITION = cp.ElementwiseKernel(
    'T z, T residual, T inverse_mass, T mass, T viscosity', 'T out',
    'out = mass*z + (viscosity*inverse_mass)*residual;', 'legendre_pressure_precondition',
)

# Each axis stores the diagonals of the velocity mass and stiffness, and the
# second lower mass diagonal aligned with the rows (including two leading zeros).
_MOMENTUM = cp.ElementwiseKernel(
    'raw float64 u, raw float64 mx, raw float64 my, '
    'int32 n, int32 width, float64 mass, float64 viscosity', 'float64 out', r'''
    const int x = (i % width) / n, y = i % n;
    double m = 0., k = 0.;
    for (int dx = -2; dx <= 2; dx += 2) {
        const int j = x + dx;
        if (j < 0 || j >= n) continue;
        const double wx = dx == 0 ? mx[x] : mx[n + (dx < 0 ? x : j)];
        for (int dy = -2; dy <= 2; dy += 2) {
            const int l = y + dy;
            if (l < 0 || l >= n || (mass == 0. && dx != 0 && dy != 0)) continue;
            const double wy = dy == 0 ? my[y] : my[n + (dy < 0 ? y : l)];
            const double value = u[i + dx*n + dy];
            if (mass != 0.) m += (wx * wy) * value;
            if (viscosity != 0.) {
                if (dx == 0 && dy == 0)
                    k += (mx[2*n + x] * wy + wx * my[2*n + y]) * value;
                else if (dx == 0) k += (mx[2*n + x] * wy) * value;
                else if (dy == 0) k += (wx * my[2*n + y]) * value;
            }
        }
    }
    out = mass * m + viscosity * k;
    ''', 'legendre_stokes_momentum',
)

# Projection has only the diagonal and second lower diagonal. D1 shifts by one
# and never touches the constant pressure row; its nonzero value is derivative.
_DIVERGENCE = cp.ElementwiseKernel(
    'raw T u, raw T px, raw T py, int32 n, int32 width, T derivative', 'T out', r'''
    const int mode = i % width, x = mode / n, y = mode % n;
    const auto cell = 2*i - mode;
    T vx = 0., vy = 0.;
    if (x > 0) {
        vx = py[y] * u[cell - n];
        if (y >= 2) vx += py[n + y] * u[cell - n - 2];
    }
    if (y > 0) {
        vy = px[x] * u[cell + width - 1];
        if (x >= 2) vy += px[n + x] * u[cell + width - 1 - 2*n];
    }
    out = mode == 0 ? 0. : derivative * (vx + vy);
    ''', 'legendre_stokes_divergence',
)
_TRANSPOSE = cp.ElementwiseKernel(
    'raw T p, raw T px, raw T py, int32 n, int32 width, T derivative', 'T out', r'''
    const int mode = i % width, x = mode / n, y = mode % n;
    const auto component = i / width;
    const auto cell = (component / 2) * width + mode;
    T value = 0.;
    if (component % 2 == 0 && x + 1 < n) {
        value = py[y] * p[cell + n];
        if (y + 2 < n) value += py[n + y + 2] * p[cell + n + 2];
    } else if (component % 2 != 0 && y + 1 < n) {
        value = px[x] * p[cell + 1];
        if (x + 2 < n) value += px[n + x + 2] * p[cell + 1 + 2*n];
    }
    out = derivative * value;
    ''', 'legendre_stokes_divergence_transpose',
)


def _bands(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lower = np.zeros(len(matrix))
    if len(matrix) > 2:
        lower[2:] = np.diag(matrix, k=-2)
    return matrix.diagonal(), lower


def _axis(n: int, length: float) -> tuple[cp.ndarray, cp.ndarray]:
    scale = basis.mass_scale(length)
    mass = basis.mass_reference(n) * scale
    stiffness = basis.stiffness_reference(n) * basis.stiffness_scale(length)
    projection = basis.projection_reference(n) * scale
    momentum = cp.asarray(np.stack((*_bands(mass), stiffness.diagonal())))
    return momentum, cp.asarray(np.stack(_bands(projection)))


def _natural_basis(blocks: tuple[Array, ...], dtype: type[np.float32] | type[np.float64]) -> cp.ndarray:
    if len(blocks) == 1:
        return cp.asarray(blocks[0], dtype=dtype)
    even, odd = blocks
    mid, n = len(even), len(even)+len(odd)
    # The eigenvalue axis remains parity packed; only the input axis is natural.
    full = np.zeros((n, n), dtype=dtype, order='F')
    full[::2, :mid] = even
    full[1::2, mid:] = odd
    return cp.asarray(full, order='F')


def _tensor(values: cp.ndarray, qx: cp.ndarray, qy: cp.ndarray, weight: cp.ndarray | None,
            *, mean_zero: bool = False) -> cp.ndarray:
    n = qx.shape[0]
    # A common right factor lets all rows share one GEMM, even with many loads.
    transformed = qx.T @ (values.reshape(-1, n) @ qy).reshape(-1, n, n)
    if mean_zero:
        transformed[:, 0, 0] = 0.
    if weight is not None:
        transformed *= weight
    result = ((qx @ transformed).reshape(-1, n) @ qy.T).reshape(values.shape)
    if mean_zero:
        result[..., 0] = 0.
    return result


class VelocityForms:
    """Exact full-space Legendre mass and stiffness for both pressure spaces."""

    def __init__(self, space: Space) -> None:
        self.space = space
        self.n = space.size
        self.width = space.velocity_dofs
        self._mx, self._px = _axis(self.n, space.lx)
        self._my, self._py = _axis(self.n, space.ly)

    def _momentum(self, velocity: cp.ndarray, mass: float | cp.ndarray,
                  viscosity: float | cp.ndarray) -> cp.ndarray:
        # An explicit output fixes the iteration domain for both host scalars
        # and the 0-D device shifts supplied by a captured Woodbury solve.
        out = cp.empty(velocity.size, dtype=cp.float64)
        _MOMENTUM(velocity.ravel(), self._mx, self._my, self.n, self.width, mass, viscosity, out)
        return out.reshape(velocity.shape)

    def mass(self, velocity: cp.ndarray) -> cp.ndarray:
        return self._momentum(velocity, 1., 0.)

    def stiffness(self, velocity: cp.ndarray) -> cp.ndarray:
        return self._momentum(velocity, 0., 1.)


class Stokes(VelocityForms):
    """Weak Stokes on a rectangle, with component-major velocity and natural pressure order."""

    def __init__(self, space: Space, *, tolerance: float, krylov_tolerance: float,
                 max_iterations: int, cache_size: int) -> None:
        if (not isfinite(tolerance) or tolerance <= 0 or not isfinite(krylov_tolerance)
                or krylov_tolerance <= 0 or max_iterations < 1 or cache_size < 1):
            raise ValueError('Invalid spectral Stokes controls')
        super().__init__(space)
        self.tolerance = tolerance
        self.krylov_tolerance = krylov_tolerance
        self.max_iterations = max_iterations
        self.cache_size = cache_size
        self._derivative = float(basis.divergence_reference(self.n)[1, 0]) if self.n > 1 else 0.

        velocity = _TensorInverse(space, parity=self.n >= _BAND_PARITY_MIN_SIZE)
        qy = tuple(cp.asarray(q, order='F') for q in velocity.qy)
        self._eigenvalues = cp.asarray(velocity.eigenvalues)
        self._helmholtz = (Helmholtz(self._mx, cp.asarray(velocity.ly), qy)
                           if self.n >= _BAND_MIN_SIZE else None)
        self._mass_inverse = MassInverse(space) if self.n >= _MASS_SWEEP_MIN_SIZE else None
        self._velocity_basis = None
        if self._mass_inverse is None:
            vy = qy[0] if len(qy) == 1 else _natural_basis(velocity.qy, np.float64)
            self._velocity_basis = _natural_basis(velocity.qx, np.float64), vy

        pressure = _MassSchurInverse(space, parity=False)
        self._pqx, self._pqy = cp.asarray(pressure.qx[0]), cp.asarray(pressure.qy[0])
        self._schur_weight = cp.asarray(1. / pressure.denominator)
        legendre = basis.legendre_mass_diagonal(self.n)
        pressure_mass = np.outer(legendre * basis.mass_scale(space.lx),
                                 legendre * basis.mass_scale(space.ly)).ravel()
        self._inverse_pressure_mass = cp.asarray(1. / pressure_mass)
        self._single = None
        if self.n >= _REFINE_MIN_SIZE:
            vx, vy = (_natural_basis(blocks, np.float32) for blocks in (velocity.qx, velocity.qy))
            self._single = _SingleBasis(vx, vy, *(a.astype(cp.float32) for a in (
                self._pqx, self._pqy, self._px, self._py, self._schur_weight, self._inverse_pressure_mass,
            )))
        self._cache: OrderedDict[tuple[float, float], _Shift] = OrderedDict()
        self.refinement_iterations = 0
        self.solve_calls = self.right_hand_sides = self.helmholtz_applications = 0
        self.total_iterations = 0  # Batched rounds, not a sum of individual lane counts.

    def inverse_mass(self, load: cp.ndarray) -> cp.ndarray:
        if self._mass_inverse is not None:
            return self._mass_inverse.apply(load)
        assert self._velocity_basis is not None
        return _tensor(load, *self._velocity_basis, None)

    def divergence(self, velocity: cp.ndarray) -> cp.ndarray:
        return _DIVERGENCE(velocity.ravel(), self._px, self._py, self.n, self.width,
                           self._derivative, size=velocity.size // 2).reshape(
                               (*velocity.shape[:-1], self.width))

    def _transpose(self, pressure: cp.ndarray, derivative: float) -> cp.ndarray:
        return _TRANSPOSE(pressure.ravel(), self._px, self._py, self.n, self.width,
                          derivative, size=2*pressure.size).reshape(
                              (*pressure.shape[:-1], 2*self.width))

    def gradient(self, pressure: cp.ndarray) -> cp.ndarray:
        """The weak gradient -D^T, with no contribution from the pressure gauge."""
        return self._transpose(pressure, -self._derivative)

    def _shift(self, mass: float, viscosity: float) -> _Shift:
        key = mass, viscosity
        if key not in self._cache:
            weight = None
            if viscosity and (self._helmholtz is None or self._single is not None):
                weight = self._eigenvalues * viscosity
                weight += mass
                cp.reciprocal(weight, out=weight)
            approximate = weight.astype(cp.float32) if self._single is not None and weight is not None else None
            exact = self._helmholtz.factor(mass, viscosity) if self._helmholtz is not None else weight
            if len(self._cache) == self.cache_size:
                self._cache.popitem(last=False)
            self._cache[key] = _Shift(exact, approximate)
        self._cache.move_to_end(key)
        return self._cache[key]

    def _inverse(self, load: cp.ndarray, factor: cp.ndarray | Bands | None) -> cp.ndarray:
        self.helmholtz_applications += 1
        if isinstance(factor, Bands):
            assert self._helmholtz is not None
            return self._helmholtz.apply(load, factor)
        assert self._velocity_basis is not None
        return _tensor(load, *self._velocity_basis, factor)

    def _single_correction(self, residual: cp.ndarray, single: _SingleBasis, shift: _Shift,
                           mass: float, viscosity: float) -> cp.ndarray:
        """Propose one scaled FP32 pressure update. The caller checks it in FP64."""
        derivative = np.float32(self._derivative)
        m, v = np.float32(mass), np.float32(viscosity)

        def schur32(p: cp.ndarray) -> cp.ndarray:
            t = _TRANSPOSE(p.ravel(), single.px, single.py, self.n, self.width,
                           derivative, size=2*p.size)
            u = _tensor(t, single.vqx, single.vqy, shift.approximate)
            return _DIVERGENCE(u, single.px, single.py, self.n, self.width,
                               derivative, size=p.size).reshape(p.shape)

        def precondition32(r: cp.ndarray) -> cp.ndarray:
            z = _tensor(r, single.pqx, single.pqy, single.weight, mean_zero=True)
            return _PRECONDITION(z, r, single.inverse_pressure_mass, m, v, z)

        peak = cp.max(cp.abs(residual), axis=1, keepdims=True)
        r32 = (residual/cp.where(peak > 0., peak, 1.)).astype(cp.float32)
        target32 = row_dot(r32, r32, axis=1, keepdims=True)*np.float32(_REFINE_RTOL**2)
        delta, it = pcg(r32, schur32, precondition32, target32, min(45, self.max_iterations))
        self.refinement_iterations += it
        return delta.astype(cp.float64)*peak

    def _pressure(self, rhs: cp.ndarray, shift: _Shift, mass: float, viscosity: float
                  ) -> tuple[cp.ndarray, cp.ndarray | None, cp.ndarray]:
        # Normalize each lane so squaring neither loses small RHS nor overflows large ones.
        scale = cp.max(cp.abs(rhs), axis=1, keepdims=True)
        if not bool(cp.any(scale != 0.)):
            return cp.zeros_like(rhs), None, cp.ones(len(rhs), dtype=cp.bool_)
        scale = cp.where(scale > 0., scale, 1.)
        rhs /= scale
        norms = row_dot(rhs, rhs, axis=1, keepdims=True)
        target = norms*self.krylov_tolerance**2

        def recover(p: cp.ndarray) -> cp.ndarray:
            return self._inverse(self._transpose(p, self._derivative), shift.exact)

        def schur(p: cp.ndarray) -> cp.ndarray:
            return self.divergence(recover(p))

        def precondition(r: cp.ndarray) -> cp.ndarray:
            # The inverse mass-Schur term is exact; the pressure-mass term is only
            # a preconditioner for viscosity. CG always applies the actual Schur operator.
            if not mass:
                return r*(viscosity*self._inverse_pressure_mass)
            z = _tensor(r, self._pqx, self._pqy, self._schur_weight, mean_zero=True)
            return _PRECONDITION(z, r, self._inverse_pressure_mass, mass, viscosity, z)

        def defect(p: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
            correction = recover(p)
            residual = rhs-self.divergence(correction)
            error = row_dot(residual, residual, axis=1, keepdims=True)
            return correction, residual, error

        seed = None
        residual = rhs
        single = self._single if mass and viscosity else None
        if single is not None:
            # Keep only updates that reduce every unfinished lane's squared
            # defect by a factor of 100. Otherwise resume from the last good seed.
            for _ in range(_REFINE_STEPS):
                candidate = self._single_correction(residual, single, shift, mass, viscosity)
                if seed is not None:
                    candidate += seed
                correction, new_residual, error = defect(candidate)
                if bool((error <= target).all()):
                    return self._pressure_result(candidate, correction, scale, error, target)
                if not bool(((error < .01*norms) | (error <= target)).all()):
                    break
                seed, residual, norms = candidate, new_residual, error

        # An inaccurate seeded solve gets a final FP64 solve from the original RHS.
        candidate, it = pcg(residual, schur, precondition, target, self.max_iterations)
        self.total_iterations += it
        if seed is not None:
            candidate += seed
        correction, _, error = defect(candidate)
        if seed is not None and not bool((error <= target).all()):
            candidate, it = pcg(rhs, schur, precondition, target, self.max_iterations)
            self.total_iterations += it
            correction, _, error = defect(candidate)
        return self._pressure_result(candidate, correction, scale, error, target)

    @staticmethod
    def _pressure_result(p: cp.ndarray, velocity: cp.ndarray, scale: cp.ndarray,
                         error: cp.ndarray, target: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        p *= scale
        p[:, 0] = 0.
        velocity *= scale
        return p, velocity, (error <= target).ravel()

    def solve(self, load: cp.ndarray, continuity: cp.ndarray, *, mass: float,
              viscosity: float) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Solve Au - D^T p = load and Du = continuity (ignoring the gauge)."""
        mass, viscosity = float(mass), float(viscosity)
        if (not isfinite(mass) or not isfinite(viscosity) or mass < 0. or viscosity < 0.
                or max(mass, viscosity) == 0.):
            raise ValueError('Require finite mass, viscosity >= 0 and at least one nonzero')
        if (load.ndim != 2 or load.shape[1] != 2*self.width
                or continuity.shape != (load.shape[0], self.width)):
            raise ValueError('Invalid Stokes load shapes')

        # Solve for w = scale*u so a tiny or large shift does not overflow
        # the reciprocal Helmholtz diagonal or scale the pressure unknown.
        scale = max(mass, viscosity)
        m, v = mass/scale, viscosity/scale
        shift = self._shift(m, v)
        velocity = self._inverse(load, shift.exact)
        valid = cp.ones(len(load), dtype=cp.bool_)
        if self.width > 1:
            rhs = self.divergence(velocity)
            rhs *= -1.
            rhs[:, 1:] += scale * continuity[:, 1:]
            pressure, correction, valid = self._pressure(rhs, shift, m, v)
            if correction is not None:
                velocity += correction
        else:
            pressure = cp.zeros_like(continuity)
        velocity /= scale
        self.solve_calls += 1
        self.right_hand_sides += load.shape[0]
        metrics = self._metrics(velocity, pressure, load, continuity, mass, viscosity)
        checked = metrics._replace(valid=metrics.valid & valid)
        return velocity, pressure, checked.rows(cp)

    def _metrics(self, velocity: cp.ndarray, pressure: cp.ndarray, load: cp.ndarray,
                 continuity: cp.ndarray, mass: float, viscosity: float) -> ColumnChecks:
        # Check the natural-order weak equations, independently of the
        # transformed inverse and of the recursive Krylov residual.
        momentum = self._momentum(velocity, mass, viscosity)
        if self.width > 1:
            momentum += self.gradient(pressure)
            defect = self.divergence(velocity)[:, 1:] - continuity[:, 1:]
            div_error = cp.max(cp.abs(defect), axis=1)
        else:
            div_error = cp.zeros(load.shape[0], dtype=cp.float64)
        momentum -= load
        mom_error = cp.max(cp.abs(momentum), axis=1) / (1. + cp.max(cp.abs(load), axis=1))
        finite = (cp.isfinite(velocity).all(axis=1) & cp.isfinite(pressure).all(axis=1)
                  & cp.isfinite(mom_error) & cp.isfinite(div_error))
        valid = finite & (mom_error <= 100*self.tolerance) & (div_error <= 100*self.tolerance)
        return ColumnChecks(mom_error, div_error, valid)
