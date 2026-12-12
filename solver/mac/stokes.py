"""Coupled shifted Stokes solve, exact pressure gauge and bounded LU reuse."""

from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from .grid import Array


class StokesGrid(Protocol):
    @property
    def size(self) -> int: ...
    @property
    def np(self) -> int: ...
    @property
    def nx(self) -> int: ...
    @property
    def ny(self) -> int: ...


class StokesOperators(Protocol):
    """Sparse coupled operators shared by closed and periodic-channel MAC."""

    @property
    def grid(self) -> StokesGrid: ...
    @property
    def K(self) -> Any: ...
    @property
    def G(self) -> Any: ...
    @property
    def D(self) -> Any: ...


@dataclass
class StokesResult:
    velocity: Array
    pressure: Array
    residual: float
    divergence_inf: float
    _column_checks: tuple[Array, Array] | None = field(default=None, kw_only=True, repr=False, compare=False)


def split_columns(batch: StokesResult) -> Iterator[StokesResult]:
    """Split a packed solve, retaining batch diagnostics for backends without column checks."""
    checks = getattr(batch, '_column_checks', None)
    for k in range(batch.velocity.shape[1]):
        if checks is None:
            residual, divergence = batch.residual, batch.divergence_inf
        else:
            residuals, divergences = checks
            residual, divergence = float(residuals[k]), float(divergences[k])
        yield StokesResult(batch.velocity[:, k], batch.pressure[:, :, k], residual, divergence)


@dataclass(frozen=True)
class ColumnNorms:
    """Full-grid infinity norms, before scaling the momentum residual."""

    defect: Array
    force: Array
    divergence: Array

    @classmethod
    def from_fields(cls, defect: Array, force: Array, divergence: Array) -> 'ColumnNorms':
        def maxima(field: Array) -> Array:
            return np.asarray([np.max(np.abs(column)) for column in field.T])

        return cls(maxima(defect), maxima(force), maxima(divergence))

    def checked_result(self, velocity: Array, pressure: Array, *, batched: bool,
                       tolerance: float, finite: bool, vmax: float) -> StokesResult:
        """Accept by the original batch norms. Report each response on its own scale."""
        residual = float(self.defect.max() / (1 + self.force.max()))
        divergence = float(self.divergence.max())
        if (not finite or not np.isfinite(residual) or not np.isfinite(divergence)
                or residual > tolerance or divergence > tolerance * (1 + vmax)):
            raise RuntimeError(f'Stokes residual={residual:.3e}, divergence={divergence:.3e}')
        if not batched:
            return StokesResult(velocity[:, 0], pressure[:, :, 0], residual, divergence)
        checks = (self.defect / (1 + self.force), self.divergence)
        return StokesResult(velocity, pressure, residual, divergence, _column_checks=checks)


class StokesBackend(Protocol):
    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult: ...


class DirectStokes:
    def __init__(self, operators: StokesOperators, cache_size: int = 4, tolerance: float = 1e-9) -> None:
        if cache_size < 1 or tolerance <= 0 or not np.isfinite(tolerance):
            raise ValueError('Invalid solver controls')
        self.ops = operators
        self.cache_size = cache_size
        self.tolerance = tolerance
        self.cache: OrderedDict = OrderedDict()
        self.factorizations = 0
        self.factorization_seconds = 0.0
        self.solve_seconds = 0.0

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult:
        if not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0 or mass + viscosity <= 0:
            raise ValueError('Require mass,viscosity >= 0 and nonzero total')
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.ops.grid.size or not np.isfinite(rhs).all():
            raise ValueError('Invalid Stokes RHS')
        key = (float(mass), float(viscosity))
        if key not in self.cache:
            start = perf_counter()
            L = mass * sp.eye(self.ops.grid.size, format='csr') + viscosity * self.ops.K
            # One dependent continuity row and one pressure gauge are removed together.
            # All continuity rows are checked after the solve; pressure is then mean-zero.
            A = sp.bmat([[L, self.ops.G[:, :-1]], [-self.ops.D[:-1, :], None]], format='csc')
            self.cache[key] = (splu(A), L)
            self.factorizations += 1
            self.factorization_seconds += perf_counter() - start
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        lu, L = self.cache[key]
        two_dimensional = rhs.ndim == 2
        force = rhs if two_dimensional else rhs[:, None]
        start = perf_counter()
        sol = lu.solve(np.vstack([force, np.zeros((self.ops.grid.np - 1, force.shape[1]))]))
        self.solve_seconds += perf_counter() - start
        velocity = sol[: self.ops.grid.size]
        pressure = np.vstack([sol[self.ops.grid.size :], np.zeros((1, force.shape[1]))])
        pressure -= pressure.mean(axis=0)
        defect = L @ velocity + self.ops.G @ pressure - force
        norms = ColumnNorms.from_fields(defect, force, self.ops.D @ velocity)
        grid = self.ops.grid
        return norms.checked_result(
            velocity, pressure.reshape(grid.ny, grid.nx, -1), batched=two_dimensional,
            tolerance=self.tolerance, finite=bool(np.isfinite(sol).all()), vmax=float(np.max(np.abs(velocity))),
        )
