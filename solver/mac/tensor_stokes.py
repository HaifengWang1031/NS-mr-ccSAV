"""Shift-reusable MAC Stokes solve by tensor diagonalization and Schur CG."""
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from ._transforms import TensorAxes, TensorTransform, TensorTransforms
from ._wall_preconditioner import WallPairPreconditioner
from .grid import Array, MACGrid
from .kernels import (
    packed_divergence,
    packed_divergence_transpose,
    packed_divergence_transpose_vector,
    packed_divergence_vector,
)
from .operators import MACOperators
from .stokes import ColumnNorms, StokesResult


@dataclass(frozen=True)
class _TensorBasis:
    axes: TensorAxes
    eigenvalues: Array


def _eigenvalues_1d(n: int, spacing: float, transform: TensorTransform) -> Array:
    if transform == "dct2":
        angles = np.pi * np.arange(n) / n
    elif transform == "dst1":
        angles = np.pi * np.arange(1, n + 1) / (n + 1)
    else:
        angles = np.pi * np.arange(1, n + 1) / n
    return (2.0 - 2.0 * np.cos(angles)) / spacing**2


def _tensor_basis(
    shape: tuple[int, int],
    spacings: tuple[float, float],
    transforms: TensorAxes,
) -> _TensorBasis:
    ny, nx = shape
    hy, hx = spacings
    transform_y, transform_x = transforms
    eigenvalues_y = _eigenvalues_1d(ny, hy, transform_y)
    eigenvalues_x = _eigenvalues_1d(nx, hx, transform_x)
    return _TensorBasis(
        transforms,
        eigenvalues_y[:, None] + eigenvalues_x[None, :],
    )


def _column_means(values: Array) -> Array:
    return np.asarray([np.mean(values[:, column]) for column in range(values.shape[1])])


class TensorStokes:
    """No-slip MAC Stokes backend that reuses fixed tensor eigenspaces for all shifts.

    The velocity Helmholtz blocks are inverted exactly by tensor DST/DCT transforms.
    The pressure Schur complement is applied exactly and solved by preconditioned
    conjugate gradients on the mean-zero pressure space. ``wall_pair`` corrects
    the free-slip approximation for parallel no-slip walls; ``wall_cross`` also
    restores perpendicular-wall coupling to first order. Passing a grid avoids
    sparse matrix assembly.
    """

    def __init__(
        self,
        operators: MACOperators | MACGrid,
        tolerance: float = 1e-9,
        krylov_tolerance: float = 1e-12,
        max_iterations: int = 100,
        matrix_free_operators: bool = True,
        reuse_transform_buffers: bool = True,
        *,
        preconditioner: Literal["poisson", "wall_pair", "wall_cross"] = "poisson",
        fft_workers: int = 1,
    ) -> None:
        if (
            tolerance <= 0
            or krylov_tolerance <= 0
            or not np.isfinite([tolerance, krylov_tolerance]).all()
            or max_iterations < 1
        ):
            raise ValueError("Invalid solver controls")
        if not isinstance(matrix_free_operators, bool):
            raise ValueError("matrix_free_operators must be a bool")
        if not isinstance(reuse_transform_buffers, bool):
            raise ValueError("reuse_transform_buffers must be a bool")
        if preconditioner not in ("poisson", "wall_pair", "wall_cross"):
            raise ValueError("Invalid pressure Schur preconditioner")
        if type(fft_workers) is not int or fft_workers < 1:
            raise ValueError("fft_workers must be a positive integer")
        start = perf_counter()
        self.ops = (MACOperators(operators, matrix_free=matrix_free_operators)
                    if isinstance(operators, MACGrid) else operators)
        self.tolerance = tolerance
        self.krylov_tolerance = krylov_tolerance
        self.max_iterations = max_iterations
        self.matrix_free_operators = matrix_free_operators
        self.reuse_transform_buffers = reuse_transform_buffers
        self._transforms = TensorTransforms(fft_workers)
        grid = self.ops.grid
        self._u_basis = _tensor_basis(
            (grid.ny, grid.nx - 1), (grid.hy, grid.hx), ("dst2", "dst1")
        )
        self._v_basis = _tensor_basis(
            (grid.ny - 1, grid.nx), (grid.hy, grid.hx), ("dst1", "dst2")
        )
        self._pressure_basis = _tensor_basis(
            (grid.ny, grid.nx), (grid.hy, grid.hx), ("dct2", "dct2")
        )
        pressure_scale = float(np.max(self._pressure_basis.eigenvalues))
        self._pressure_positive = self._pressure_basis.eigenvalues > (
            100.0 * np.finfo(float).eps * pressure_scale
        )
        self._wall = (
            WallPairPreconditioner(grid, self._pressure_basis.eigenvalues,
                                   self._transforms,
                                   cross=preconditioner == "wall_cross")
            if preconditioner != "poisson" else None
        )
        self.setup_seconds = perf_counter() - start
        self.solve_seconds = 0.0
        self.solves = 0
        self.right_hand_sides = 0
        self.total_iterations = 0
        self.last_iterations: tuple[int, ...] = ()

    def _divergence(self, velocity: Array) -> Array:
        if not self.matrix_free_operators:
            return np.asarray(self.ops.D @ velocity)
        grid = self.ops.grid
        if velocity.shape[1] == 1:
            result = packed_divergence_vector(
                velocity[:, 0], grid.nx, grid.ny, grid.hx, grid.hy
            )
            return result[:, None]
        return packed_divergence(velocity, grid.nx, grid.ny, grid.hx, grid.hy)

    def _divergence_transpose(self, pressure: Array) -> Array:
        if not self.matrix_free_operators:
            return np.asarray(self.ops.D.T @ pressure)
        grid = self.ops.grid
        if pressure.shape[1] == 1:
            result = packed_divergence_transpose_vector(
                pressure[:, 0], grid.nx, grid.ny, grid.hx, grid.hy
            )
            return result[:, None]
        return packed_divergence_transpose(
            pressure, grid.nx, grid.ny, grid.hx, grid.hy
        )

    def _apply_inverse(self, values: Array, basis: _TensorBasis, shift: Array) -> Array:
        transformed = self._transforms.transform(values, basis.axes, inverse=False, overwrite=False)
        transformed /= shift[:, :, None]
        return self._transforms.transform(transformed, basis.axes, inverse=True,
                                          overwrite=self.reuse_transform_buffers)

    def _velocity_inverse(
        self, values: Array, u_shift: Array, v_shift: Array
    ) -> Array:
        grid = self.ops.grid
        columns = values.shape[1]
        u_values = values[: grid.nu].reshape(grid.ny, grid.nx - 1, columns)
        v_values = values[grid.nu :].reshape(grid.ny - 1, grid.nx, columns)
        u_solution = self._apply_inverse(u_values, self._u_basis, u_shift)
        v_solution = self._apply_inverse(v_values, self._v_basis, v_shift)
        return np.vstack(
            [u_solution.reshape(grid.nu, columns), v_solution.reshape(grid.nv, columns)]
        )

    def _pressure_poisson_inverse(self, values: Array) -> Array:
        grid = self.ops.grid
        vector_input = values.ndim == 1
        columns = np.asarray(values, dtype=float).reshape(grid.np, -1)
        columns = columns - _column_means(columns)
        pressure = columns.reshape(grid.ny, grid.nx, -1)
        transformed = self._transforms.transform(pressure, self._pressure_basis.axes,
                                                 inverse=False, overwrite=self.reuse_transform_buffers)
        transformed = np.divide(
            transformed,
            self._pressure_basis.eigenvalues[:, :, None],
            out=np.zeros_like(transformed),
            where=self._pressure_positive[:, :, None],
        )
        solution = self._transforms.transform(transformed, self._pressure_basis.axes,
                                              inverse=True, overwrite=self.reuse_transform_buffers)
        result = solution.reshape(grid.np, -1)
        result -= _column_means(result)
        return result[:, 0] if vector_input else result

    def _pressure_operators(
        self, mass: float, viscosity: float, u_shift: Array, v_shift: Array,
    ) -> tuple[LinearOperator, LinearOperator]:
        """Build the mean-zero Schur action and the preconditioner for this shift."""
        def schur_action(pressure: Array) -> Array:
            mean_zero = pressure - _column_means(pressure)
            lifted = self._divergence_transpose(mean_zero)
            result = self._divergence(
                self._velocity_inverse(lifted, u_shift, v_shift)
            )
            result -= _column_means(result)
            return np.asarray(result)

        def precondition(pressure: Array) -> Array:
            mean_zero = pressure - _column_means(pressure)
            result = (
                mass * self._pressure_poisson_inverse(mean_zero)
                + viscosity * mean_zero
            )
            return result - _column_means(result)

        pressure_size = self.ops.grid.np
        schur = LinearOperator(
            (pressure_size, pressure_size),
            matvec=lambda pressure: schur_action(pressure[:, None])[:, 0],
            dtype=float,
        )
        if self._wall is not None and viscosity > 0:
            preconditioner = LinearOperator(
                (pressure_size, pressure_size),
                matvec=self._wall.for_shift(mass, viscosity),
                dtype=float,
            )
        else:
            preconditioner = LinearOperator(
                (pressure_size, pressure_size),
                matvec=lambda pressure: precondition(pressure[:, None])[:, 0],
                dtype=float,
            )
        return schur, preconditioner

    def _solve_pressure(
        self, pressure_rhs: Array, schur: LinearOperator, preconditioner: LinearOperator,
    ) -> tuple[Array, tuple[int, ...]]:
        """Run CG independently for each column, keeping the original pressure gauge."""
        pressures = np.empty_like(pressure_rhs)
        iterations = []
        for column in range(pressure_rhs.shape[1]):
            iteration_count = 0

            def count_iteration(_: Array) -> None:
                nonlocal iteration_count
                iteration_count += 1

            if np.max(np.abs(pressure_rhs[:, column])) == 0.0:
                pressure = np.zeros(pressure_rhs.shape[0])
                info = 0
            else:
                pressure, info = cg(
                    schur,
                    pressure_rhs[:, column],
                    M=preconditioner,
                    rtol=self.krylov_tolerance,
                    atol=0.0,
                    maxiter=self.max_iterations,
                    callback=count_iteration,
                )
            if info != 0:
                raise RuntimeError(f"Pressure Schur CG failed with info={info}")
            pressures[:, column] = pressure - pressure.mean()
            iterations.append(iteration_count)

        pressures -= _column_means(pressures)
        return pressures, tuple(iterations)

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult:
        if (
            not np.isfinite([mass, viscosity]).all()
            or min(mass, viscosity) < 0
            or mass + viscosity <= 0
        ):
            raise ValueError("Require mass,viscosity >= 0 and nonzero total")
        if (
            rhs.ndim not in (1, 2)
            or rhs.shape[0] != self.ops.grid.size
            or not np.isfinite(rhs).all()
        ):
            raise ValueError("Invalid Stokes RHS")

        start = perf_counter()
        two_dimensional = rhs.ndim == 2
        force = (
            np.asarray(rhs, dtype=float)
            if two_dimensional
            else np.asarray(rhs, dtype=float)[:, None]
        )
        u_shift = mass + viscosity * self._u_basis.eigenvalues
        v_shift = mass + viscosity * self._v_basis.eigenvalues
        inverse_force = self._velocity_inverse(force, u_shift, v_shift)
        pressure_rhs = -self._divergence(inverse_force)
        del inverse_force
        pressure_rhs -= pressure_rhs.mean(axis=0)

        schur, preconditioner = self._pressure_operators(mass, viscosity, u_shift, v_shift)
        pressures, iterations = self._solve_pressure(pressure_rhs, schur, preconditioner)

        pressure_lift = self._divergence_transpose(pressures)
        velocity_rhs = force + pressure_lift
        velocity = self._velocity_inverse(np.asarray(velocity_rhs), u_shift, v_shift)
        del velocity_rhs
        if viscosity == 0:
            defect = mass * velocity
        else:
            defect = self.ops.apply_K(velocity)
            defect *= viscosity
            if mass == 1:
                defect += velocity
            elif mass != 0:
                defect += mass * velocity
        defect -= pressure_lift
        defect -= force
        norms = ColumnNorms.from_fields(defect, force, self._divergence(velocity))
        self.solve_seconds += perf_counter() - start
        self.solves += 1
        self.right_hand_sides += force.shape[1]
        self.total_iterations += sum(iterations)
        self.last_iterations = iterations
        grid = self.ops.grid
        return norms.checked_result(
            velocity, pressures.reshape(grid.ny, grid.nx, -1), batched=two_dimensional,
            tolerance=self.tolerance, finite=bool(np.isfinite(velocity).all() and np.isfinite(pressures).all()),
            vmax=float(np.max(np.abs(velocity))),
        )
