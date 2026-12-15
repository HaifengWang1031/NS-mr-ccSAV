"""The CPU half of the CUDA assembly can be checked without optional dependencies."""
import numpy as np
import pytest
from scipy.sparse.linalg import spsolve
from skfem import MeshTri

from solver.fem import FEMModel, MeshSpace, Space
from solver.fem.cuda._assembly import VelocityLayout, shifted_system


def test_free_order_and_wall_values_match_the_host_model() -> None:
    host = FEMModel(Space(5, 3, lx=2.), nu=.02)
    layout = VelocityLayout(host)
    field = np.arange(len(host.free_dofs), dtype=np.float64)
    expected = host.state(.1, field, .2)
    actual = layout.unpack(.1, field, .2)
    np.testing.assert_array_equal(actual.u, expected.u)
    np.testing.assert_array_equal(actual.v, expected.v)
    np.testing.assert_array_equal(layout.pack(expected), field)
    expected.u[0] = .1
    with pytest.raises(ValueError, match='wall'):
        layout.pack(expected)


def test_shifted_graph_recovers_full_taylor_hood_equations() -> None:
    mesh = MeshTri.init_tensor(np.array([0., .05, .2, .8, 1.]), np.array([0., .1, .6, .8]))
    model = FEMModel(MeshSpace(mesh), nu=.01)
    graph, stiffness, scale = shifted_system(model)
    n = len(model.free_dofs)
    load = np.random.default_rng(27).normal(size=(n, 2))
    rhs = np.zeros((len(scale), 2))
    rhs[:n] = load
    for shift in (0., .002, .1):
        matrix = graph.copy()
        matrix.data += shift*stiffness
        np.testing.assert_allclose(matrix.toarray(), matrix.T.toarray(), atol=1e-14)
        solution = scale[:, None]*spsolve(matrix, scale[:, None]*rhs)
        velocity, pressure = solution[:n], solution[n:-1]
        balance = model.mass @ velocity + shift*(model.stiffness @ velocity) - model.divergence.T @ pressure
        np.testing.assert_allclose(balance, load, rtol=0, atol=2e-12)
        np.testing.assert_allclose(model.divergence @ velocity, 0., atol=2e-12)
        np.testing.assert_allclose(model.pressure_weights @ pressure, 0., atol=2e-12)
