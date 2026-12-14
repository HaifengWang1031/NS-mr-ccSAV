"""Large channel bases keep both reflection parities, including mean flow."""
import numpy as np
from numpy.polynomial.legendre import legvander
import pytest

from solver.fourier_legendre import ChannelSpace
from solver.fourier_legendre.modes import Diagonal, Modes


def test_high_order_wall_derivative_and_separate_column_failure() -> None:
    """Compare both fields to ordinary Legendre synthesis at a high wave number."""
    from solver.fourier_legendre.fields import Transforms

    space = ChannelSpace(1, 512, 307.2)
    modes = Modes.build(space, 1.)
    op = Diagonal(space, modes, ratio=1.)
    fields = Transforms(space, modes, op, 0., 1.)
    q = np.random.default_rng(910).normal(size=(2, *space.shape))
    q /= np.linalg.norm(q, axis=(-1, -2), keepdims=True)
    q[0, 1] = 0.
    q[1, 0] = 0.
    for v in q:
        direct = fields.evaluate(v.ravel(), space.x, space.quadrature[0], modes)
        np.testing.assert_allclose(fields.sample(v.ravel())[:4], direct[:4], rtol=1.e-11, atol=1.e-11)
    rhs = q.reshape(2, -1)
    _, good = op.solve_checked(rhs, 1., 0., 1.e-10)
    assert good.valid.all() and good.constraint.max() < 5.e-11
    op.transverse[1, 1] *= .5
    _, bad = op.solve_checked(rhs, 1., 0., 1.e-10)
    assert bad.valid.tolist() == [True, False]


@pytest.mark.parametrize('n', [128, 129])
def test_full_dimension_and_energy_orthogonality_after_merging(n: int) -> None:
    space = ChannelSpace(2, n, 2.4)
    weight = 1.7
    modes = Modes.build(space, weight)
    norm = 2./(2*np.arange(n+4)+1)
    assert np.all(np.diff(modes.eigenvalues, axis=-1) >= 0.)
    for table in (modes.axial, modes.potential, modes.curl, modes.eigenvalues):
        np.testing.assert_array_equal(table[:, 1:3], table[:, 3:])

    for field, scale in enumerate((1., weight)):
        for k in (0, 2):
            axial = modes.axial[field, k]
            normal = k*space.kappa*modes.potential[field, k]
            curl = modes.curl[field, k]/np.sqrt(modes.eigenvalues[field, k, :, None])
            mass = (axial*norm)@axial.T+(normal*norm)@normal.T
            stiffness = (curl*norm)@curl.T
            np.testing.assert_allclose(scale*mass, np.eye(n), atol=2.e-12, rtol=0.)
            np.testing.assert_allclose(scale*stiffness, np.eye(n), atol=3.e-11, rtol=0.)


def test_shifted_physical_fields_against_unsplit_shen_system() -> None:
    """Compare off-grid fields, independent of eigenvector order and signs."""
    space = ChannelSpace(2, 129, 2.4)
    weight = 1.7
    modes = Modes.build(space, weight)
    op = Diagonal(space, modes, ratio=1.)
    mass, shift = 1.2, .003
    norm = 2./(2*np.arange(space.n+4)+1)
    # An axial load with components of both parities through the highest degree.
    force = np.random.default_rng(61).normal(size=space.n+4)
    rhs = modes.axial@(norm*force)
    rhs[1] *= weight
    result, checks = op.solve_checked(rhs.reshape(1, -1), mass, shift, 1.e-10)
    assert checks.valid.all()
    coeff = result.reshape(space.shape)
    basis = legvander(np.linspace(-1., 1., 47), space.n+3)
    for field in (0, 1):
        for k in (0, 2):
            u, p, j = space.raw(bool(field), k)
            a = (u.T*norm)@u+(k*space.kappa)**2*(p.T*norm)@p
            b = (j.T*norm)@j
            direct = np.linalg.solve(mass*a+shift*b, u.T@(norm*force))
            for raw, table in ((u, modes.axial), (p, modes.potential), (j, modes.curl)):
                expected = basis@(raw@direct)
                recovered = basis@(coeff[field, k]@table[field, k])
                np.testing.assert_allclose(recovered, expected, atol=2.e-10, rtol=2.e-12)
