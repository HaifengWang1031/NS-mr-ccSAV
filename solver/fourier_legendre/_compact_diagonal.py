"""Apply one real eigenbasis per absolute wave and parity, on CPU or CUDA."""
from __future__ import annotations

from typing import Any

import numpy as np

from ._compact_modes import CompactModes
from .modes import Diagonal
from .space import ChannelSpace


class CompactDiagonal(Diagonal):
    """Keep the public energy coordinates and share one rotation across both phases."""

    def __init__(self, space: ChannelSpace, modes: CompactModes, ratio: float, xp: Any = np) -> None:
        self._setup_grid(space, modes.eigenvalues, ratio, xp)
        self.mean_axial = xp.asarray(modes.map(0, 0, 'axial')[:, 0].copy())
        self.blocks = xp.asarray(modes.blocks)
        self.shen = True
        self.dz = xp.asarray(-(2.*np.arange(space.n+2)+3))
        self._indices(space, modes)

    def _indices(self, space: ChannelSpace, modes: CompactModes) -> None:
        # Each rotation sees both phases and all right-hand sides as a batch.
        # Duplicate the mean on input to make a rectangular batch. Discard
        # the redundant row on output, also for the adjoint operation.
        k, n = space.kmax, space.n
        rows = np.arange(self.size, dtype=np.int32).reshape(space.shape)
        paired = np.stack((rows[:, :k+1], rows[:, np.r_[0, k+1:2*k+1]]))
        energy = np.take_along_axis(paired, modes.order[None], axis=-1)
        shen = paired.reshape(*paired.shape[:-1], n//2, 2).swapaxes(-1, -2)

        def permutations(packed: np.ndarray) -> tuple[Any, Any]:
            indices = packed.ravel()
            inverse = np.empty(self.size, dtype=np.int32)
            inverse[indices] = np.arange(indices.size, dtype=np.int32)
            return self.xp.asarray(indices), self.xp.asarray(inverse)

        self._pack_q, self._unpack_q = permutations(energy)
        self._pack_c, self._unpack_c = permutations(shen)

    def _rotate(self, vector: Any, pack: Any, blocks: Any, unpack: Any) -> Any:
        flat = vector.reshape(-1, self.size)
        rows = flat[:, pack].reshape(-1, *blocks.shape[:-1])
        result = self.rows(rows, blocks).reshape(len(flat), -1)
        return result[:, unpack].reshape(vector.shape)

    def expand(self, q: Any) -> Any:
        """Energy coordinates to the underlying unrotated Shen basis."""
        return self._rotate(q, self._pack_q, self.blocks, self._unpack_c)

    def adjoint(self, load: Any) -> Any:
        """Test a Shen load against the same energy basis used by expand."""
        return self._rotate(load, self._pack_c, self.blocks.swapaxes(-1, -2), self._unpack_q)

    def _normal(self, paired: Any) -> Any:
        """Transverse components in b_j=P_j-P_{j+2}, including the phase swap."""
        n = self.shape[-1]
        result = self.xp.zeros((*paired.shape[:-1], n+2))
        result[:, 0, :, :-2] = paired[:, 0]
        result[:, 0, :, 2:] -= paired[:, 0]
        result[:, 0] /= self.dz
        result[:, 1, :, :-2] = paired[:, 1]
        return self.wave*result

    def divergence(self, vectors: Any) -> tuple[Any, Any]:
        # Compute the axial derivative using p'_j=P_{j+3}-P_{j+1} and
        # -b'_j=(2j+3)P_{j+1}. The axial mean has no streamwise derivative.
        c = self.expand(vectors.reshape(-1, *self.shape))
        axial = self.xp.zeros((*c.shape[:-1], self.shape[-1]+2))
        axial[:, 0, :, :-2] = -c[:, 0]
        axial[:, 0, :, 2:] += c[:, 0]
        axial[:, 1, :, :-2] = -self.dz[:-2]*c[:, 1]
        dx = self.wave*axial[:, :, self.partner, :]
        normal = self._normal(c[:, :, self.partner, :])
        coeff = self.xp.zeros((*c.shape[:-1], self.shape[-1]+4))
        coeff[..., 1:-1] = dx+normal*self.dz
        return coeff, self.matmul(self.matmul(self.X, coeff), self.Z.T)
