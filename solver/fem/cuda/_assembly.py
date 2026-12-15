"""Build a fixed CSR graph for every mass + shift * stiffness system."""
from typing import Any

import numpy as np
import scipy.sparse as sp

from solver.fem import FEMModel
from solver.core import State


class VelocityLayout:
    """Keep only the free and wall maps after releasing the host basis tables."""

    def __init__(self, host: FEMModel) -> None:
        x, y = host.component_dofs
        if (not np.array_equal(x, np.arange(0, 2*len(x), 2)) or not np.array_equal(y, x+1)
                or not np.array_equal(host.free_dofs[1::2], host.free_dofs[::2]+1)
                or np.any(host.free_dofs[::2] % 2)):
            raise ValueError('Expected paired, interleaved P2 components')
        self.size = len(x)
        self.active = host.free_dofs[::2]//2
        self.wall = host.boundary_dofs[::2]//2

    def pack(self, state: State) -> np.ndarray:
        for field in (state.u, state.v):
            if (not isinstance(field, np.ndarray) or field.shape != (self.size,) or np.iscomplexobj(field)
                    or not np.isfinite(field).all() or field[self.wall].any()):
                raise ValueError('Expected finite real P2 coefficients with zero wall values')
        return np.column_stack((state.u[self.active], state.v[self.active])).astype(np.float64, copy=False).ravel()

    def unpack(self, t: float, velocity: np.ndarray, r: float) -> State:
        full = np.zeros((2, self.size))
        full[:, self.active] = velocity.reshape(-1, 2).T
        return State(t, full[0], full[1], r)


def shifted_system(host: FEMModel) -> tuple[Any, np.ndarray, np.ndarray]:
    """Return the scaled saddle matrix, aligned stiffness values and scaling.

    Negating the continuity equations and the gauge multiplier makes the
    system symmetric, without removing a pressure test or pinning a node.
    Retain structural slots even when a particular shift cancels an entry.
    """
    b = host.divergence
    c = sp.csr_matrix(host.pressure_weights[:, None])
    base = sp.bmat([[host.mass, -b.T, None], [-b, None, c], [None, c.T, None]], format='csr')
    linear = sp.block_diag((host.stiffness, sp.csr_matrix((len(host.pressure_weights)+1,)*2)), format='csr')
    graph = abs(base) + abs(linear)
    graph.sort_indices()
    rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
    graph.data = np.asarray(base[rows, graph.indices]).ravel()
    # Balance the P2 mass, divergence rows and gauge without shifting any
    # pressure diagonal. Undo this congruence before all residual checks.
    inverse = 1./host.mass.diagonal()
    pressure = 1./np.sqrt(b.power(2) @ inverse)
    scaling = np.r_[np.sqrt(inverse), pressure, 1./np.linalg.norm(pressure*host.pressure_weights)]
    if not np.isfinite(scaling).all():
        raise ValueError('Degenerate pressure test in FEM system')
    multipliers = scaling[rows]*scaling[graph.indices]
    graph.data *= multipliers
    return graph, np.asarray(linear[rows, graph.indices]).ravel()*multipliers, scaling
