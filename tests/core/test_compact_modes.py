"""Check that parity storage changes neither coordinates nor reconstructed maps."""
import numpy as np
import pytest

from solver.fourier_legendre._compact_modes import CompactModes
from solver.fourier_legendre.modes import Modes
from solver.fourier_legendre.space import ChannelSpace


def test_compact_modes_retain_the_sorted_basis_for_both_fourier_phases() -> None:
    space = ChannelSpace(3, 128, 2.4)
    dense = Modes.build(space, 1.7)
    compact = CompactModes.build(space, 1.7)
    assert compact.blocks.flags.c_contiguous
    assert compact.blocks.shape == (2, space.kmax+1, 2, 64, 64)
    np.testing.assert_array_equal(compact.eigenvalues, dense.eigenvalues)
    q = np.random.default_rng(77).normal(size=space.shape)
    for field in (0, 1):
        for row in range(2*space.kmax+1):
            wave = row if row <= space.kmax else row-space.kmax
            grouped = q[field, row, compact.order[field, wave]].reshape(2, 1, -1)
            coefficients = (grouped@compact.blocks[field, wave]).reshape(2, -1).T.ravel()
            raw = space.raw(bool(field), wave)
            for component, basis in zip(('axial', 'potential', 'curl'), raw):
                expected = getattr(dense, component)[field, row]
                np.testing.assert_array_equal(compact.map(field, row, component), expected)
                np.testing.assert_allclose(basis@coefficients, q[field, row]@expected,
                                           rtol=1.e-12, atol=1.e-10)


@pytest.mark.parametrize('n', [126, 129])
def test_compact_modes_require_equal_shen_blocks(n: int) -> None:
    with pytest.raises(ValueError, match='even n'):
        CompactModes.build(ChannelSpace(2, n), 1.)
