"""Cell-centred thermal transport and shifted diffusion on a closed MAC grid."""

import numpy as np
from numba import njit
from scipy.fft import dstn, idstn

from .grid import Array, MACGrid


@njit(cache=True)
def temperature_advection(u: Array, v: Array, temperature: Array, hx: float, hy: float) -> Array:
    """Centred conservative flux minus half the cell divergence times temperature.

    Only internal faces contribute. The simplified stencil has opposite
    coefficients on either side of each shared face, even off the divergence
    constraint. At a solid wall the normal flux is zero.
    """
    ny, nx = temperature.shape
    if u.shape != (ny, nx + 1) or v.shape != (ny + 1, nx):
        raise ValueError("Invalid MAC face shape for temperature transport")
    result = np.empty(temperature.shape, dtype=np.float64)
    scale_x, scale_y = 0.5 / hx, 0.5 / hy
    for j in range(ny):
        for i in range(nx):
            east = u[j, i + 1] * temperature[j, i + 1] if i + 1 < nx else 0.0
            west = u[j, i] * temperature[j, i - 1] if i > 0 else 0.0
            north = v[j + 1, i] * temperature[j + 1, i] if j + 1 < ny else 0.0
            south = v[j, i] * temperature[j - 1, i] if j > 0 else 0.0
            result[j, i] = scale_x * (east - west) + scale_y * (north - south)
    return result


@njit(cache=True, inline="always")
def _laplacian_at(field: Array, j: int, i: int, scale_x: float, scale_y: float) -> float:
    """Positive Laplacian with the odd ghost values at the midpoint walls."""
    ny, nx = field.shape
    center = field[j, i]
    east = field[j, i + 1] if i + 1 < nx else -center
    west = field[j, i - 1] if i > 0 else -center
    north = field[j + 1, i] if j + 1 < ny else -center
    south = field[j - 1, i] if j > 0 else -center
    return scale_x * ((center - east) + (center - west)) + scale_y * ((center - north) + (center - south))


@njit(cache=True)
def _apply_laplacian(field: Array, scale_x: float, scale_y: float) -> Array:
    ny, nx = field.shape
    result = np.empty(field.shape, dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            result[j, i] = _laplacian_at(field, j, i, scale_x, scale_y)
    return result


@njit(cache=True)
def _column_residuals(
    solution: Array, rhs: Array, mass: float, diffusivity: float, scale_x: float, scale_y: float
) -> Array:
    """Check every cell of each original stencil equation without a defect array."""
    ncol, ny, nx = rhs.shape
    residuals = np.empty(ncol, dtype=np.float64)
    for col in range(ncol):
        rhs_norm, defect_norm = 0.0, 0.0
        field = solution[col]
        for j in range(ny):
            for i in range(nx):
                value = field[j, i]
                expected = rhs[col, j, i]
                defect = mass * value - expected
                if diffusivity:
                    defect += diffusivity * _laplacian_at(field, j, i, scale_x, scale_y)
                if not np.isfinite(defect) or not np.isfinite(value):
                    residuals.fill(np.inf)
                    return residuals
                defect_norm = max(defect_norm, abs(defect))
                rhs_norm = max(rhs_norm, abs(expected))
        residuals[col] = defect_norm / (1 + rhs_norm)
    return residuals


class TemperatureHelmholtz:
    """Shifted Dirichlet Helmholtz solve using batched orthonormal DST-II."""

    def __init__(self, grid: MACGrid, *, fft_workers: int = 1, tolerance: float = 1e-9) -> None:
        if isinstance(fft_workers, bool) or not isinstance(fft_workers, int) or fft_workers < 1:
            raise ValueError("fft_workers must be a positive integer")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Temperature tolerance must be positive and finite")
        self.grid = grid
        self.fft_workers = fft_workers
        self.tolerance = tolerance
        self._shape = (grid.ny, grid.nx)
        self._scale_x, self._scale_y = 1 / grid.hx**2, 1 / grid.hy**2
        sin_x = np.sin((np.pi / (2 * grid.nx)) * np.arange(1, grid.nx + 1))
        sin_y = np.sin((np.pi / (2 * grid.ny)) * np.arange(1, grid.ny + 1))
        self._eigenvalues = 4 * (self._scale_y * sin_y[:, None]**2 + self._scale_x * sin_x**2)
        self._cached_shift: tuple[float, float, Array] | None = None

    def apply_K(self, temperature: Array) -> Array:
        """Apply the positive temperature Laplacian to one cell-centred field."""
        if temperature.shape != self._shape:
            raise ValueError("Invalid cell-centred temperature shape")
        return _apply_laplacian(temperature, self._scale_x, self._scale_y)

    def _inverse_diagonal(self, mass: float, diffusivity: float) -> Array:
        cached = self._cached_shift
        if cached is not None and cached[0] == mass and cached[1] == diffusivity:
            return cached[2]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            diagonal = mass + diffusivity * self._eigenvalues
            np.reciprocal(diagonal, out=diagonal)
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise ValueError("Invalid shifted temperature diagonal")
        self._cached_shift = (mass, diffusivity, diagonal)
        return diagonal

    def solve_columns(self, rhs: Array, *, mass: float, diffusivity: float) -> tuple[Array, float]:
        """Solve a batch of shape (n_rhs, ny, nx) and return its maximum relative residual."""
        solution, residuals = self.solve_with_residuals(rhs, mass=mass, diffusivity=diffusivity)
        return solution, float(np.max(residuals))

    def solve_with_residuals(self, rhs: Array, *, mass: float, diffusivity: float) -> tuple[Array, Array]:
        """Keep each thermal check paired with its corresponding momentum response."""
        if (not np.isfinite(mass) or not np.isfinite(diffusivity)
                or mass < 0 or diffusivity < 0 or (mass == 0 and diffusivity == 0)):
            raise ValueError("Temperature mass and diffusivity must be finite, nonnegative and not both zero")
        if (rhs.ndim != 3 or rhs.shape[0] == 0 or rhs.shape[1:] != self._shape
                or not np.isfinite(rhs).all()):
            raise ValueError("Invalid temperature RHS batch")
        if diffusivity == 0:
            solution = rhs / mass
        else:
            diagonal = self._inverse_diagonal(mass, diffusivity)
            modal = dstn(rhs, type=2, axes=(-2, -1), norm="ortho", workers=self.fft_workers)
            modal *= diagonal
            solution = idstn(modal, type=2, axes=(-2, -1), norm="ortho",
                            overwrite_x=True, workers=self.fft_workers)
        residuals = _column_residuals(solution, rhs, mass, diffusivity, self._scale_x, self._scale_y)
        residual = float(np.max(residuals))
        if not np.isfinite(residual) or residual > self.tolerance:
            raise RuntimeError(f"Temperature Helmholtz residual={residual:.3e}")
        return solution, residuals
