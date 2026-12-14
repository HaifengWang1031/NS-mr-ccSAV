"""Diagnostics shared by the shifted spectral solves."""
from __future__ import annotations

from typing import Any, NamedTuple


class ColumnChecks(NamedTuple):
    """One value per RHS, on either NumPy or CuPy.

    The constraint can include a modal defect. Coupled solves also carry the
    physical divergence for the public result. Keep the flags per column
    until both equations have passed their own scaled tolerances.
    """

    residual: Any
    constraint: Any
    valid: Any
    divergence: Any = None

    def rows(self, xp: Any) -> Any:
        columns = self[:-1] if self.divergence is None else self
        return xp.stack(columns, axis=1)

    @classmethod
    def from_rows(cls, rows: Any) -> ColumnChecks:
        """Read columns as views so a device check needs no host transfer."""
        return cls(*rows.T)

    def worst(self) -> ColumnChecks:
        """Reduce the per-column verdicts only for a stage summary."""
        return ColumnChecks(self.residual.max(), self.constraint.max(), self.valid.all())
