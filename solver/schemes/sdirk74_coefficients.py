"""Seven-stage, fourth-order IMEX-SDIRK pair, IMEX-RK-mr-ccSAV.pdf, A.2.

C includes the input at index zero. A and D use stages 1..7, AHAT and
DHAT use stages 0..6. A and AHAT are cumulative, with output weights
in their last rows. D and DHAT multiply loads in successive increments.
This module supplies coefficients only, with no stepper or SAV policy.
"""
from fractions import Fraction

import numpy as np


def _table(*rows: str) -> np.ndarray:
    """Read the nonzero triangle as exact fractions, padding to seven columns."""
    table = np.full((7, 7), Fraction(0), dtype=object)
    for i, row in enumerate(rows):
        table[i, :i + 1] = [Fraction(value) for value in row.split()]
    table.setflags(write=False)
    return table


_C = np.array([Fraction(n, 14) for n in (0, 1, 3, 6, 7, 10, 12, 14)], dtype=object)
_C.setflags(write=False)
_A = _table(
    "1/14",
    "1/7 1/14",
    "65/336 55/336 1/14",
    "223/1470 47/294 86/735 1/14",
    "10627/76272 421/2724 3257/19068 13589/76272 1/14",
    "16/105 3301/27240 4919/27240 3887/19068 4059/31780 1/14",
    "1403/7560 241/3024 913/5040 29/144 439/3024 205/1512 1/14",
)
_AHAT = _table(
    "1/14",
    "-1/14 2/7",
    "-31/168 4/21 71/168",
    "1/6 41/210 -3/14 37/105",
    "7/60 2/105 89/840 11/120 8/21",
    "23/336 17/168 13/168 1/24 8/21 3/16",
    "-15/224 7369/24192 151/48384 3491/16128 587/2304 -3575/48384 8755/24192",
)


def _float64(values: np.ndarray) -> np.ndarray:
    result = values.astype(np.float64)
    result.setflags(write=False)
    return result


C = _float64(_C)
A = _float64(_A)
AHAT = _float64(_AHAT)
# Difference the rational rows before rounding to the solver precision.
D = _float64(np.diff(_A, axis=0, prepend=0))
DHAT = _float64(np.diff(_AHAT, axis=0, prepend=0))
