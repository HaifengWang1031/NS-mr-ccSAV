"""Algebraic checks only. No integration or model construction."""
from fractions import Fraction as Q
from itertools import product

import numpy as np

from solver.schemes import sdirk74_coefficients as pair


def test_stage_indices_and_incremental_coefficients():
    c = pair._C
    assert list(c) == [Q(n, 14) for n in (0, 1, 3, 6, 7, 10, 12, 14)]
    np.testing.assert_array_equal(pair.C, c.astype(float))
    assert np.all(pair._A.diagonal() == Q(1, 14))
    for exact, cumulative, increments in (
        (pair._A, pair.A, pair.D), (pair._AHAT, pair.AHAT, pair.DHAT)
    ):
        assert exact.shape == (7, 7)
        assert np.all(np.triu(exact, 1) == 0)
        np.testing.assert_array_equal(exact.sum(axis=1), c[1:])
        np.testing.assert_array_equal(cumulative, exact.astype(float))
        previous = np.vstack((np.zeros_like(exact[:1]), exact[:-1]))
        np.testing.assert_array_equal(increments, (exact - previous).astype(float))
        np.testing.assert_allclose(increments.cumsum(axis=0), cumulative, rtol=0, atol=3e-16)
        np.testing.assert_allclose(increments.sum(axis=1), np.diff(pair.C), rtol=0, atol=3e-16)
    for array in (pair.C, pair.A, pair.AHAT, pair.D, pair.DHAT):
        assert array.dtype == np.float64 and not array.flags.writeable


def test_all_mixed_order_conditions_through_four_for_common_nodes():
    implicit = np.full((8, 8), Q(0), dtype=object)
    explicit = implicit.copy()
    implicit[1:, 1:] = pair._A
    explicit[1:, :-1] = pair._AHAT
    partitions = (implicit, explicit)
    c = pair._C
    for output in partitions:
        b = output[-1]
        for power in range(4):
            assert b @ (c**power) == Q(1, power + 1)
        for a in partitions:
            assert b @ a @ c == Q(1, 6)
            assert b @ (c * (a @ c)) == Q(1, 8)
            assert b @ a @ (c**2) == Q(1, 12)
        for a, other in product(partitions, repeat=2):
            assert b @ a @ other @ c == Q(1, 24)


def test_strict_coercivity_bound_by_exact_schur_complements():
    d = pair._A.copy()
    d[1:] -= pair._A[:-1]
    shifted = (d + d.T) * Q(1, 2) - Q(3, 250) * np.eye(7, dtype=object)
    for i in range(7):
        pivot = shifted[i, i]
        assert isinstance(pivot, Q) and pivot > 0
        column = shifted[i + 1:, i]
        shifted[i + 1:, i + 1:] -= np.outer(column, column) / pivot
