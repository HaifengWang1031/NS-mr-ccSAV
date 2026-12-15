"""Check the shared Shen field tables and their weighted adjoints."""
import numpy as np

from solver.fourier_legendre._compact_diagonal import CompactDiagonal
from solver.fourier_legendre._compact_fields import CompactTransforms
from solver.fourier_legendre._compact_modes import CompactModes
from solver.fourier_legendre.fields import Transforms
from solver.fourier_legendre.modes import Diagonal, Modes, apply_rows
from solver.fourier_legendre.space import ChannelSpace


def test_shared_wall_tables_match_dense_modes_and_quadrature() -> None:
    s = ChannelSpace(4, 128, 2.4)
    amplitude, weight = .7, 2.1
    dense = Modes.build(s, weight)
    reference = Transforms(s, dense, Diagonal(s, dense, 1.), amplitude, weight)
    modes = CompactModes.build(s, weight)
    op = CompactDiagonal(s, modes, 1.)
    tables = CompactTransforms(s, op, amplitude, weight)
    rng = np.random.default_rng(3)
    q = rng.normal(size=op.size)
    q /= np.linalg.norm(q)
    fields = reference.sample(q)
    np.testing.assert_allclose(tables.sample(q), fields, atol=2.e-11, rtol=2.e-13)
    paired = op.expand(q.reshape(s.shape))[:, op.partner]
    normal = op._normal(paired[None])[0]
    sampled = op.X@normal@op.normal_basis(op.Z).T
    np.testing.assert_allclose(sampled, [fields.w, fields.bz-tables.lift[2]], atol=2.e-13, rtol=0.)
    np.testing.assert_allclose(tables.center(q), reference.center(q), atol=2.e-13, rtol=0.)
    np.testing.assert_allclose(tables.magnetic_potential(q), reference.magnetic_potential(q),
                               atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(tables.project(*fields[:4]), reference.project(*fields[:4]),
                               atol=2.e-13, rtol=0.)
    # Keep the axial mean in the archived stream row, including its highest mode.
    exported = apply_rows(q.reshape(s.shape), dense.potential)
    exported[0, 0] = q[:s.n]@dense.axial[0, 0]
    np.testing.assert_allclose(tables.canonical(q), exported, atol=2.e-14, rtol=0.)

    # Check the signs in both phase swaps and the magnetic wave² term
    # against the integral of the independently reconstructed fields.
    fx, fz, g = rng.normal(size=(3, *fields.u.shape))
    work = fields.u*fx+fields.w*fz+weight*fields.j*g
    expected = s.length*work.mean(axis=0)@s.quadrature[1]
    np.testing.assert_allclose(q@tables.load(fx, fz, g), expected, atol=2.e-12, rtol=1.e-13)
    assert abs(q@tables.nonlinear(q, .6, .6*weight)) < 2.e-12


def test_compact_solve_rejects_only_the_damaged_normal_column() -> None:
    class DamagedNormal(CompactDiagonal):
        def _normal(self, paired: np.ndarray) -> np.ndarray:
            normal = super()._normal(paired)
            normal[1, 1] *= .5
            return normal

    s = ChannelSpace(3, 128, 2.4)
    op = DamagedNormal(s, CompactModes.build(s, 1.), 1.)
    loads = np.zeros((2, *s.shape))
    loads[:, 1, 2, 0] = 1.
    _, checks = op.solve_checked(loads.reshape(2, -1), 1., .01, 1.e-10)
    np.testing.assert_array_equal(checks.valid, [True, False])
