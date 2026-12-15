"""Resident cuDSS factors and original-equation checks for weak P2/P1 loads."""
from __future__ import annotations

from typing import NamedTuple
from weakref import finalize

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import csr_matrix
from nvmath.sparse.advanced import DirectSolver, DirectSolverMatrixType

from solver.fem import FEMModel
from solver.schemes.device_stage import DeviceLoads, DeviceResponses

from solver.cuda.stage_arrays import combine, dot
from ._assembly import shifted_system
from ._quadrature import DeviceQuadrature


class _Factor:
    """Keep the RHS shape, storage and symbolic analysis fixed for the matrix lifetime."""

    def __init__(self, matrix: csr_matrix, kind: DirectSolverMatrixType, columns: int = 2) -> None:
        self.rhs = cp.zeros((matrix.shape[0], columns), dtype=cp.float64, order='F')
        self.solver = DirectSolver(matrix, self.rhs, options={'sparse_system_type': kind})
        self.close = finalize(self, self.solver.free)
        self.solver.plan()


class Checks(NamedTuple):
    residual: cp.ndarray
    constraint: cp.ndarray
    finite_divergence: cp.ndarray
    bounds: cp.ndarray
    second_defect: cp.ndarray
    scale: cp.ndarray


class Stokes:
    """One exact shifted factor for both stage responses and one SPD mass factor."""

    def __init__(self, host: FEMModel, quadrature: DeviceQuadrature) -> None:
        self.n = len(host.free_dofs)
        self._quadrature = quadrature
        self.mass = csr_matrix(host.mass.tocsr())
        self.stiffness = csr_matrix(host.stiffness.tocsr())
        self.div = csr_matrix(host.divergence)
        self.bt = csr_matrix(host.divergence.T.tocsr())
        self.weights = cp.asarray(host.pressure_weights)
        self.area = float(host.pressure_weights.sum())
        diagonal = host.mass.diagonal()
        row_bound = np.max(np.asarray(abs(host.mass).sum(axis=1)).ravel()/diagonal)
        self._scale = cp.asarray(1./(diagonal*row_bound))

        graph, linear, scaling = shifted_system(host)
        self._scaling = cp.asarray(scaling)
        self._matrix = csr_matrix(graph)
        self._base = self._matrix.data.copy()
        self._linear = cp.asarray(linear)
        self._shift: float | None = None
        self.factorizations = 0
        self.solves = 0
        # The closed P2 mass is two identical uncoupled component blocks.
        if not host._mass_factor.components:
            raise ValueError('Expected identical component mass matrices')
        scalar_mass = csr_matrix(host.mass[::2, ::2].tocsr())
        self._mass = _Factor(scalar_mass, DirectSolverMatrixType.SPD, columns=4)
        self._mass.solver.factorize()
        self._mixed: _Factor | None = None

    def close(self) -> None:
        self._mass.close()
        if self._mixed is not None:
            self._mixed.close()

    def _factor(self, shift: float) -> _Factor:
        if shift != self._shift:
            self._shift = None
            combine((1., self._base), (shift, self._linear), out=self._matrix.data)
            if self._mixed is None:
                self._mixed = _Factor(self._matrix, DirectSolverMatrixType.SYMMETRIC)
            self._mixed.solver.factorize()
            self.factorizations += 1
            self._shift = shift
        assert self._mixed is not None
        return self._mixed

    def inverse_mass(self, first: cp.ndarray, second: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        self._mass.rhs[:, :2] = first.reshape(-1, 2)
        self._mass.rhs[:, 2:] = second.reshape(-1, 2)
        result = self._mass.solver.solve()
        return result[:, :2].ravel(), result[:, 2:].ravel()

    def solve(self, loads: cp.ndarray, shift: float) -> DeviceResponses:
        """Check both RHS independently, including all pressure rows and the integral gauge."""
        factor = self._factor(shift)
        cp.multiply(loads.T, self._scaling[:self.n, None], out=factor.rhs[:self.n])
        solution = factor.solver.solve()
        solution *= self._scaling[:, None]
        self.solves += 1
        velocity = solution[:self.n]
        pressure = solution[self.n:-1]
        defect = self.mass @ velocity + shift*(self.stiffness @ velocity) - self.bt @ pressure - loads.T
        weak = cp.abs(defect).max(axis=0)/(1+cp.abs(loads).max(axis=1))
        gauge = cp.abs(self.weights @ pressure)
        continuity = cp.abs(self.div @ velocity).max(axis=0)
        bounds = cp.abs(loads*self._scale).max(axis=1)

        # Pair the four required mass inversions into two solves. The second
        # response's coefficient check travels with the combined stage defect.
        v, w = velocity.T
        p, q = pressure.T
        first, adv = self.inverse_mass(defect[:, 0], loads[1])
        coefficient = cp.abs(first).max()/(1+bounds[0])
        scale = cp.sqrt(cp.maximum(0., dot(loads[1], adv))*dot(w, self.mass @ w))
        # Pointwise divergence is a diagnostic, not the weak P1 constraint.
        div = self._quadrature.divergence
        finite = cp.isfinite(div(v)).all() & cp.isfinite(div(w)).all()
        checks = Checks(cp.maximum(weak.max(), coefficient), cp.maximum(gauge, continuity).max(),
                        finite, bounds, defect[:, 1], scale)
        return DeviceResponses(DeviceLoads(loads[0], loads[1], checks), v, w, p, q)
