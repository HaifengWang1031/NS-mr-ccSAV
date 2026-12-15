"""Store one pair of even/odd Shen factors per field and nonnegative wave."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .modes import _parity_blocks, _parity_rows
from .space import Array, ChannelSpace


@dataclass(frozen=True)
class CompactModes:
    """Keep the same sorted energy coordinates and rates as the dense modes.

    At each (field, wave), q[order] groups the even eigenmodes before the odd
    ones. Multiplying each group by its block gives raw Shen coefficients.
    Cosine and sine rows share both the permutation and the two blocks.
    """

    space: ChannelSpace
    blocks: Array
    order: NDArray[np.int64]
    eigenvalues: Array

    @classmethod
    def build(cls, space: ChannelSpace, weight: float) -> CompactModes:
        """Factor a single Fourier wave at a time, without expanded field tables."""
        n, waves = space.n, space.kmax+1
        if n < 128 or n % 2:
            raise ValueError('Compact modes require an even n >= 128')
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError('Expected positive finite magnetic weight')
        blocks = np.empty((2, waves, 2, n//2, n//2))
        order = np.empty((2, waves, n), dtype=np.int64)
        values = np.empty(space.shape)
        norm = 2./(2*np.arange(n+4)+1)
        for field in range(2):
            for k in range(waves):
                raw = space.raw(bool(field), k)
                factors = _parity_blocks(raw, k*space.kappa, norm, weight if field else 1.,
                                         mean_flow=field == 0 and k == 0)
                rates = values[field, k]
                for parity, (_, lam, V) in enumerate(factors):
                    rates[parity::2] = lam
                    blocks[field, k, parity] = V.T
                # Match the dense stable merge even for coincident eigenvalues.
                merge = np.argsort(rates, kind='stable')
                rates[:] = rates[merge]
                inverse = np.argsort(merge)
                order[field, k] = np.concatenate((inverse[::2], inverse[1::2]))
        values[:, waves:] = values[:, 1:waves]
        return cls(space, blocks, order, values)

    def map(self, field: int, k: int, component: str) -> Array:
        """Rebuild one dense map for the mean, a cosine row or a sine row."""
        if field not in (0, 1) or not 0 <= k <= 2*self.space.kmax:
            raise ValueError('Invalid field or Fourier row')
        wave = k if k <= self.space.kmax else k-self.space.kmax
        index = ('axial', 'potential', 'curl').index(component)
        raw = self.space.raw(bool(field), wave)[index]
        n = self.space.n
        result = np.zeros((n, n+4))
        groups = self.order[field, wave].reshape(2, n//2)
        for parity, group in enumerate(groups):
            degrees = _parity_rows(parity, mean_flow=field == 0 and wave == 0)[index]
            basis = np.ascontiguousarray(raw[degrees, parity::2])
            result[group, degrees] = (basis@self.blocks[field, wave, parity].T).T
        return result
