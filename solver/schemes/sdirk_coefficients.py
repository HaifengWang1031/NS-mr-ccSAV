"""Read-only preferred SDIRK tables. Convert to binary64 only after exact differencing."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isfinite

import numpy as np

from ._sdirk_exact import EXACT


@dataclass(frozen=True, slots=True, eq=False)
class Table:
    tag: str
    order: int
    c: np.ndarray
    A: np.ndarray
    Ahat: np.ndarray
    D: np.ndarray
    Dhat: np.ndarray
    embedded: np.ndarray

    @property
    def stages(self) -> int:
        return len(self.D)

    @property
    def diagonal(self) -> float:
        return float(self.D[0, 0])

    @property
    def b(self) -> np.ndarray:
        return self.A[-1]

    @property
    def bhat(self) -> np.ndarray:
        return self.Ahat[-1]

    @property
    def S(self) -> np.ndarray:
        return _readonly((self.D+self.D.T)/2)

    @property
    def lambda_min(self) -> float:
        return float(np.linalg.eigvalsh(self.S)[0])


def _triangle(rows: tuple[str, ...]) -> np.ndarray:
    data = np.full((len(rows), len(rows)), Fraction(0), dtype=object)
    for i, row in enumerate(rows):
        values = [Fraction(v) for v in row.split()]
        if len(values) != i+1:
            raise ValueError('Invalid triangular input')
        data[i, :i+1] = values
    return data


def _readonly(a: np.ndarray) -> np.ndarray:
    # Backed by immutable bytes so callers cannot enable writing on cached arrays.
    return np.frombuffer(a.astype(np.float64).tobytes(), dtype=np.float64).reshape(a.shape)


@lru_cache(maxsize=None)
def sdirk_table(tag: str) -> Table:
    """Return the s-by-s arrays with implicit columns 1..s and explicit columns 0..s-1."""
    if tag not in EXACT:
        raise ValueError(f'Unknown SDIRK selection {tag!r}')
    p, rows, hats, weights = EXACT[tag]
    a, e = _triangle(rows), _triangle(hats)
    c = np.array([Fraction(0), *a.sum(axis=1)], dtype=object)
    w = np.array([Fraction(v) for v in weights], dtype=object)
    if not (a.shape == e.shape and np.all(e.sum(axis=1) == c[1:])
            and c[-1] == 1 and np.all(np.diff(c) > 0)
            and a[0, 0] > 0 and np.all(a.diagonal() == a[0, 0])
            and len(w) == (len(a) if p > 1 else 0)):
        raise ValueError(f'Invalid stage structure for {tag}')
    d = np.diff(a, axis=0, prepend=0)
    f = np.diff(e, axis=0, prepend=0)
    t = Table(tag, p, _readonly(c), _readonly(a), _readonly(e), _readonly(d), _readonly(f), _readonly(w))
    if not (isfinite(t.lambda_min) and t.lambda_min > 0):
        raise ValueError(f'Stage form is not positive definite for {tag}')
    return t
