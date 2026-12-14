"""Pressure-free, no-slip Stokes solves in the exact polynomial divergence kernel."""
from collections import OrderedDict
from functools import cached_property
from numbers import Real

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import SuperLU, splu

from .basis import mass_reference, stiffness_reference
from .assembly import Array, Space, velocity_mass, velocity_stiffness
from .solenoidal_woodbury import WoodburySolver


def _finite(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and bool(np.isfinite(value))


def _apply_columns(operator: sp.spmatrix, columns: Array) -> Array:
    """Keep the small SAV batch contiguous per RHS for solves and norm checks."""
    if columns.shape[1] == 1:
        return operator @ columns
    return np.stack([operator @ column for column in columns.T]).T


def _size(space: Space, minimum: int) -> int:
    if type(space.size) is not int or space.size < minimum:
        raise ValueError(f'Expected at least {minimum} Legendre velocity modes per direction')
    if not all(_finite(length) and length > 0 for length in (space.lx, space.ly)):
        raise ValueError('Rectangle lengths must be finite and positive')
    return space.size


def _clamped(n: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    a = 2*np.arange(n-2) + 3
    b = sp.diags([1/a, -1/(a+4)], [0, -2], shape=(n, n-2), format='csr')
    db = -sp.eye(n, n-2, k=-1, format='csr')
    return b, db


def curl_basis(space: Space) -> sp.csr_matrix:
    """Columns of Z are (d_y, -d_x) applied to clamped tensor polynomials.

    For phi_i = L_i - L_{i+2}, let b_i = phi_i/(2i+3) - phi_{i+2}/(2i+7).
    Then b_i' = -phi_{i+1} on [-1, 1], so both b_i and b_i' vanish at the walls.
    The two blocks use the original row-major [x mode, y mode] velocity ordering.
    """
    n = _size(space, 3)
    b, db = _clamped(n)
    return sp.vstack([sp.kron(b, (2/space.ly)*db, format='csr'),
                      sp.kron((-2/space.lx)*db, b, format='csr')], format='csr')


def full_divergence(space: Space) -> sp.csr_matrix:
    """Map packed velocity to all (n+2)^2 plain Legendre divergence coefficients."""
    n = _size(space, 1)
    # phi_i' = -(2i+3) L_{i+1}. The undifferentiated direction reaches L_{n+1}.
    phi = sp.eye(n+2, n, format='csr') - sp.eye(n+2, n, k=-2, format='csr')
    dphi = sp.diags(-(2*np.arange(n)+3.), -1, shape=(n+2, n), format='csr')
    return sp.hstack([sp.kron((2/space.lx)*dphi, phi, format='csr'),
                      sp.kron(phi, (2/space.ly)*dphi, format='csr')], format='csr')


def _curl_operators(space: Space) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Assemble the two reduced operators directly from three 1D Gram matrices.

    The velocity mass pairs first derivatives of the stream function.
    Stiffness pairs both pure derivatives and twice the mixed derivative.
    """
    n = space.size
    b, db = _clamped(n)
    mass = sp.csr_matrix(mass_reference(n))
    value = b.T @ mass @ b
    first = db.T @ mass @ db
    second = db.T @ sp.csr_matrix(stiffness_reference(n)) @ db
    sx, sy = 2/space.lx, 2/space.ly
    jac = 1/(sx*sy)
    m = (sx**2 * sp.kron(first, value, format='csr')
         + sy**2 * sp.kron(value, first, format='csr'))
    k = (sx**4 * sp.kron(second, value, format='csr')
         + sy**4 * sp.kron(value, second, format='csr')
         + 2*(sx*sy)**2 * sp.kron(first, first, format='csr'))
    return jac*m, jac*k


class SolenoidalStokes:
    """Solve Z.T (mass M + viscosity K) Z c = Z.T f and return u = Z c."""

    def __init__(self, space: Space, *, tolerance: float = 1e-10, cache_size: int = 4,
                 linear_solver: str = 'direct') -> None:
        if linear_solver not in ('direct', 'woodbury'):
            raise ValueError("linear_solver must be 'direct' or 'woodbury'")
        if not _finite(tolerance) or tolerance <= 0 or type(cache_size) is not int or cache_size < 1:
            raise ValueError('Invalid solver controls')
        self.space = space
        self.tolerance = tolerance
        self.cache_size = cache_size
        self.cache: OrderedDict[tuple[float, float], tuple[SuperLU, Array]] = OrderedDict()
        self.Z = curl_basis(space)
        self.D = full_divergence(space)
        self.mass = velocity_mass(space)
        self.stiffness = velocity_stiffness(space)
        self.woodbury = WoodburySolver(space) if linear_solver == 'woodbury' else None
        self._factorizations = 0
        self._solves = 0

    def close(self) -> None:
        """Drop shift-dependent factors without resetting performance counters."""
        self.cache.clear()
        if self.woodbury is not None:
            self.woodbury.clear()

    @property
    def factorizations(self) -> int:
        return self._factorizations if self.woodbury is None else self.woodbury.factorizations

    @property
    def solves(self) -> int:
        return self._solves if self.woodbury is None else self.woodbury.solves

    @cached_property
    def _operators(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        # Only the sparse direct path needs the assembled 2D matrices.
        return _curl_operators(self.space)

    @property
    def reduced_mass(self) -> sp.csr_matrix:
        return self._operators[0]

    @property
    def reduced_stiffness(self) -> sp.csr_matrix:
        return self._operators[1]

    def _factor(self, mass: float, viscosity: float) -> tuple[SuperLU, Array]:
        key = (mass, viscosity)
        if key not in self.cache:
            reduced = mass*self.reduced_mass + viscosity*self.reduced_stiffness
            diagonal = reduced.diagonal()
            if not np.isfinite(reduced.data).all() or np.any(diagonal <= 0):
                raise FloatingPointError('Invalid reduced Stokes matrix')
            # Symmetric scaling keeps the diagonal at one for this exact shift.
            scale = 1/np.sqrt(diagonal)
            s = sp.diags(scale)
            matrix = (s @ reduced @ s).tocsc()
            if len(self.cache) >= self.cache_size:
                self.cache.popitem(last=False)
            self.cache[key] = splu(matrix, permc_spec='MMD_AT_PLUS_A'), scale[:, None]
            self._factorizations += 1
        self.cache.move_to_end(key)
        return self.cache[key]

    def _defect(self, velocity: Array, loads: Array, mass: float, viscosity: float) -> Array:
        """Reapply the original component operators, independent of the reduction."""
        # One contiguous vector per component and RHS. Apply the original
        # operators even when cached factors are used for the reduced solve.
        defect = np.empty_like(loads, order='F')
        modes = self.space.velocity_dofs
        components = velocity.T.reshape(-1, modes)
        for u, r in zip(components, defect.T.reshape(-1, modes), strict=True):
            r[:] = mass*(self.mass @ u) + viscosity*(self.stiffness @ u)
        defect -= loads
        return defect

    def _velocity(self, rhs: Array, loads: Array, mass: float, viscosity: float) -> Array:
        if self.woodbury is None:
            lu, scale = self._factor(mass, viscosity)
            coefficients = scale * lu.solve(scale*rhs)
            self._solves += 1
        else:
            coefficients = self.woodbury.solve(rhs, mass, viscosity)
            # Refine once using the same boundary factors. Project away the
            # pressure part of the defect before solving for the correction.
            defect = self._defect(_apply_columns(self.Z, coefficients), loads, mass, viscosity)
            correction = _apply_columns(self.Z.T, defect)
            coefficients -= self.woodbury.solve(correction, mass, viscosity)
        return _apply_columns(self.Z, coefficients)

    def solve_loads(self, loads: Array, *, mass: float, viscosity: float) -> Array:
        """Solve one shift for raw weak loads of shape (2*n*n, nrhs)."""
        return self.solve_checked(loads, mass=mass, viscosity=viscosity)[0]

    def solve_checked(self, loads: Array, *, mass: float, viscosity: float) -> tuple[Array, Array, Array]:
        """Return velocity, the full weak defect A u - f, and each reduced residual.

        The full defect retains the gradient contribution needed to recover pressure.
        """
        if not all(_finite(c) and c >= 0 for c in (mass, viscosity)) or mass == viscosity == 0:
            raise ValueError('Require finite nonnegative mass and viscosity, at least one positive')
        loads = np.asarray(loads)
        if loads.ndim != 2 or loads.shape[0] != self.Z.shape[0] or loads.dtype.kind not in 'iuf':
            raise ValueError('Expected real weak load columns of shape (2*n*n, nrhs)')
        loads = np.asarray(loads, dtype=float)
        if not np.isfinite(loads).all():
            raise ValueError('Weak loads must be finite')
        if not loads.shape[1]:
            return np.empty_like(loads), np.empty_like(loads), np.empty(0)

        rhs = _apply_columns(self.Z.T, loads)
        velocity = self._velocity(rhs, loads, mass, viscosity)

        # Reapply the original component operators to the returned field. Only
        # its projection onto the curl tests must balance the applied force.
        defect = self._defect(velocity, loads, mass, viscosity)
        momentum = np.empty(loads.shape[1])
        project = self.Z.T
        for j, field in enumerate(velocity.T):
            error = np.max(np.abs(project @ defect[:, j])) / (1 + np.max(np.abs(rhs[:, j])))
            momentum[j] = error
            div = np.max(np.abs(self.D @ field))
            norm = np.max(np.abs(field))
            if (not np.isfinite([error, div, norm]).all() or error > self.tolerance
                    or div > self.tolerance*(1 + norm)):
                raise RuntimeError(f'Solenoidal Stokes column {j}: momentum={error:.3e}, divergence={div:.3e}')
        return velocity, defect, momentum
