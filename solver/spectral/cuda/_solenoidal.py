"""Resident curl-coordinate solves and full Legendre pressure recovery."""
from __future__ import annotations

from math import isfinite
from types import SimpleNamespace
from typing import TYPE_CHECKING
from weakref import finalize

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import csr_matrix

from solver.column_checks import ColumnChecks
from solver.spectral.assembly import Space
from solver.spectral.basis import mass_reference, stiffness_reference
from solver.spectral.solenoidal import SolenoidalStokes
from solver.spectral.solenoidal_pressure import PressureRecovery

from solver.cuda.stage_arrays import combine
from solver.cuda.streams import solver_stream
from ._helmholtz import MassInverse
from ._layout import StokesBatch
from ._stokes import VelocityForms

if TYPE_CHECKING:
    from nvmath.sparse.advanced import DirectSolver
    from scipy.sparse import csr_matrix as HostCSR

    from ._woodbury import WoodburySolver


# Z, D and their transposes have at most four entries per row. Use the
# original CPU matrices, one thread per row, with no sparse solver workspace
# or allocations outside the CUDA graph's private pool.
_APPLY_ROWS = cp.ElementwiseKernel(
    'raw float64 data, raw int32 indices, raw int32 offsets, raw float64 x, '
    'int32 rows, int32 cols', 'float64 out', r'''
    const int row = i % rows;
    const auto base = (i / rows) * cols;
    double sum = 0.;
    for (int j = offsets[row]; j < offsets[row+1]; ++j)
        sum += data[j] * x[base + indices[j]];
    out = sum;
    ''', 'curl_apply_rows', options=('--fmad=false',),
)


class _Rows:
    """Apply a fixed sparse map to the last axis of a vector or batch."""

    def __init__(self, matrix: HostCSR) -> None:
        self.rows, self.cols = matrix.shape
        self.data = cp.asarray(matrix.data)
        self.indices = cp.asarray(matrix.indices, dtype=cp.int32)
        self.offsets = cp.asarray(matrix.indptr, dtype=cp.int32)

    def __call__(self, values: cp.ndarray) -> cp.ndarray:
        if values.shape[-1] != self.cols:
            raise ValueError('Unexpected Legendre coefficient count')
        result = _APPLY_ROWS(self.data, self.indices, self.offsets, cp.ascontiguousarray(values),
                             self.rows, self.cols, size=values.size//self.cols*self.rows)
        return result.reshape(*values.shape[:-1], self.rows)


_MODAL_ROUNDOFF_SAFETY = 16.


class _ReducedSystem:
    """One symbolic analysis and the most recent diagonally scaled SPD factor."""

    def __init__(self, host: SolenoidalStokes) -> None:
        from nvmath.sparse import advanced

        self._cudss = advanced
        mass, stiffness = host.reduced_mass.tocsr(), host.reduced_stiffness.tocsr()
        # A shift can cancel an entry. Keep the union of the two CSR graphs.
        graph = abs(mass) + abs(stiffness)
        graph.sort_indices()
        rows = np.repeat(np.arange(graph.shape[0], dtype=np.int32), np.diff(graph.indptr))
        self._matrix = csr_matrix(graph)
        self._rows = cp.asarray(rows)
        self._mass = cp.asarray(np.asarray(mass[rows, graph.indices]).ravel())
        self._stiffness = cp.asarray(np.asarray(stiffness[rows, graph.indices]).ravel())
        self._dm = cp.asarray(mass.diagonal())
        self._dk = cp.asarray(stiffness.diagonal())
        self._rhs = cp.empty((graph.shape[0], 2), dtype=cp.float64, order='F')
        self._key: tuple[float, float] | None = None
        self._solver: DirectSolver | None = None
        self._stream: cp.cuda.Stream | None = None
        self._free: finalize | None = None
        self.factorizations = 0
        self.solves = 0

    def close(self) -> None:
        if self._free is not None:
            self._free()

    def solve(self, rhs: cp.ndarray, mass: float, viscosity: float) -> cp.ndarray:
        if self._free is not None and not self._free.alive:
            raise RuntimeError('CUDA solenoidal Stokes solver was closed')
        # Reusing a cuDSS factor on a different nonblocking stream can return
        # stale solutions. Keep its matrix, RHS and entire solve on one stream.
        if self._stream is None:
            self._stream = cp.cuda.get_current_stream()
        # Allocate on the caller so its pool owns the result through consumption.
        result = cp.empty_like(rhs, order='F')
        with solver_stream(self._stream):
            self._solve_into(rhs, mass, viscosity, result)
        return result

    def _solve_into(self, rhs: cp.ndarray, mass: float, viscosity: float, result: cp.ndarray) -> None:
        if self._key != (mass, viscosity):
            self._key = None
            self._scale = 1./cp.sqrt(mass*self._dm + viscosity*self._dk)
            combine((mass, self._mass), (viscosity, self._stiffness), out=self._matrix.data)
            self._matrix.data *= self._scale[self._rows]*self._scale[self._matrix.indices]
            if self._solver is None:
                options = {'sparse_system_type': self._cudss.DirectSolverMatrixType.SPD}
                self._solver = self._cudss.DirectSolver(self._matrix, self._rhs, options=options)
                self._free = finalize(self, self._solver.free)
                self._solver.plan()
            self._solver.factorize()
            self.factorizations += 1
            self._key = mass, viscosity

        assert self._solver is not None
        # The SAV stage is exactly one pair. Public solves may have any number of columns.
        scale = self._scale[:, None]
        for start in range(0, rhs.shape[1], 2):
            columns = rhs[:, start:start+2]
            count = columns.shape[1]
            if count == 1:
                self._rhs[:, 1] = 0.
            cp.multiply(scale, columns, out=self._rhs[:, :count])
            solution = self._solver.solve()
            cp.multiply(scale, solution[:, :count], out=result[:, start:start+2])
            self.solves += 1


class CurlStokes(VelocityForms):
    """Restrict only the linear solve to the exact polynomial divergence kernel."""

    def __init__(self, space: Space, tolerance: float, linear_solver: str = 'direct', *,
                 stiffness_scale: np.ndarray | None = None) -> None:
        host = SolenoidalStokes(space, tolerance=tolerance)
        super().__init__(space)
        self.tolerance = tolerance
        self._mass_inverse = MassInverse(space)
        self._pressure = PressureRecovery(space, xp=cp)
        self._z = _Rows(host.Z)
        self._zt = _Rows(host.Z.T.tocsr())
        self._d = _Rows(host.D)
        self._d_abs = _Rows(abs(host.D).tocsr())
        self._dz_abs = _Rows((abs(host.D) @ abs(host.Z)).tocsr())
        self._dt = _Rows(host.D.T.tocsr())
        self.reduced: _ReducedSystem | WoodburySolver
        if stiffness_scale is not None:
            import scipy.sparse as sp

            if linear_solver != 'direct':
                raise ValueError('Weighted stiffness requires the direct solver')
            n = space.size
            if stiffness_scale.shape != (n,) or np.any(stiffness_scale <= 0):
                raise ValueError('Expected one positive stiffness weight per mode')
            self._mx[2] *= cp.asarray(stiffness_scale)
            self._my[2] *= cp.asarray(stiffness_scale)
            mass_x = sp.csr_matrix(mass_reference(n)*(space.lx/2))
            mass_y = sp.csr_matrix(mass_reference(n)*(space.ly/2))
            dx = sp.diags(stiffness_reference(n).diagonal()*(2/space.lx)*stiffness_scale)
            dy = sp.diags(stiffness_reference(n).diagonal()*(2/space.ly)*stiffness_scale)
            stiffness = sp.kron(dx, mass_y, format='csr') + sp.kron(mass_x, dy, format='csr')
            z = host.Z
            reduced = sum(block.T @ (stiffness @ block) for block in (z[:n*n], z[n*n:]))
            forms = SimpleNamespace(reduced_mass=host.reduced_mass,
                                    reduced_stiffness=((reduced+reduced.T)*.5).tocsr())
            self.reduced = _ReducedSystem(forms)
        elif linear_solver == 'woodbury':
            from ._woodbury import WoodburySolver

            self.reduced = WoodburySolver(space)
        else:
            self.reduced = _ReducedSystem(host)

    def inverse_mass(self, load: cp.ndarray) -> cp.ndarray:
        return self._mass_inverse.apply(load)

    def divergence(self, velocity: cp.ndarray) -> cp.ndarray:
        return self._d(velocity)

    def gradient(self, pressure: cp.ndarray) -> cp.ndarray:
        return -self._dt(pressure*self._pressure.weights)

    def solve(self, load: cp.ndarray, *, mass: float,
              viscosity: float) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        if (not isfinite(mass) or not isfinite(viscosity) or mass < 0. or viscosity < 0.
                or max(mass, viscosity) == 0.):
            raise ValueError('Require finite mass, viscosity >= 0 and at least one nonzero')
        if isinstance(self.reduced, _ReducedSystem):
            rhs = self._zt(load)
            coefficients = self.reduced.solve(rhs.T, mass, viscosity).T
            velocity = self._z(coefficients)
            defect = self._momentum(velocity, mass, viscosity) - load
            return self._checked(load, rhs, velocity, defect, coefficients)

        packed = self.reduced.solve_refined(load, mass, viscosity, self._refined)
        return StokesBatch.unpack(packed, load, self._pressure.weights.size)

    def _refined(self, columns: cp.ndarray) -> cp.ndarray:
        """One correction using the full momentum defect and the same shift factors."""
        system = self.reduced
        assert not isinstance(system, _ReducedSystem)
        load = columns.T
        rhs = self._zt(load)
        coefficients = system.apply(rhs.T)
        velocity = self._z(coefficients.T)
        defect = self._momentum(velocity, system.mass, system.viscosity) - load
        coefficients -= system.apply(self._zt(defect).T)
        velocity = self._z(coefficients.T)
        defect = self._momentum(velocity, system.mass, system.viscosity) - load
        return self._checked(load, rhs, velocity, defect, coefficients).pack(cp)

    def _checked(self, load: cp.ndarray, rhs: cp.ndarray, velocity: cp.ndarray,
                 defect: cp.ndarray, coefficients: cp.ndarray) -> StokesBatch:
        pressure = self._pressure.recover(defect)

        # Check both the curl tests and every original momentum row after recovery.
        projected = cp.max(cp.abs(self._zt(defect)), axis=1)/(1+cp.max(cp.abs(rhs), axis=1))
        full = cp.max(cp.abs(defect + self.gradient(pressure)), axis=1)/(1+cp.max(cp.abs(load), axis=1))
        residual = cp.maximum(projected, full)
        # u=Z c is algebraically divergence-free. Floating-point evaluation of
        # D Z c has cancellation proportional to both the represented velocity
        # and the reduced coefficients that formed it. Compare the raw modal
        # residual with that a-posteriori roundoff bound, not with the physical
        # PDE tolerance. Physical divergence remains a downstream hard check.
        modal = cp.max(cp.abs(self._d(velocity)), axis=1)
        scale_u = cp.max(self._d_abs(cp.abs(velocity)), axis=1)
        scale_c = cp.max(self._dz_abs(cp.abs(coefficients)), axis=1)
        roundoff = (_MODAL_ROUNDOFF_SAFETY*np.finfo(np.float64).eps
                    * (1. + scale_u + scale_c))
        modal_ratio = modal/roundoff
        norm = cp.max(cp.abs(velocity), axis=1)
        valid = (cp.isfinite(norm) & cp.isfinite(pressure).all(axis=1)
                 & cp.isfinite(modal_ratio) & (residual <= self.tolerance) & (modal_ratio <= 1.))
        return StokesBatch(velocity, pressure, ColumnChecks(residual, modal_ratio, valid).rows(cp))
