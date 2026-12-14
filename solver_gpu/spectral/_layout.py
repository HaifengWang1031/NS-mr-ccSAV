"""Flat CUDA graph buffers for the rectangular Legendre solvers.

Keep field sizes and slices next to their encoders. Packing also accepts
NumPy, so the same layouts can be checked in CPU-only CI.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from solver.column_checks import ColumnChecks

if TYPE_CHECKING:
    import cupy as cp


class StageFields(NamedTuple):
    """Stage input, including the coefficients that change on a rejected trial."""

    velocity: cp.ndarray
    rhs: cp.ndarray
    convection: cp.ndarray
    pressure: cp.ndarray
    shift: float | cp.ndarray
    dt: float | cp.ndarray
    response: cp.ndarray

    @staticmethod
    def size(field_size: int, pressure_size: int) -> int:
        return 3*field_size + pressure_size + 3

    def pack(self, xp: Any) -> cp.ndarray:
        return xp.concatenate((self.velocity, self.rhs, self.convection, self.pressure,
                               xp.full(1, self.shift), xp.full(1, self.dt), self.response.reshape(1)))

    @classmethod
    def unpack(cls, packed: cp.ndarray, field_size: int) -> StageFields:
        end = 3*field_size
        velocity, rhs, convection = packed[:end].reshape(3, field_size)
        return cls(velocity, rhs, convection, packed[end:-3], *packed[-3:])


class StokesBatch(NamedTuple):
    """Contiguous velocity, pressure and check blocks in one replay result."""

    velocity: cp.ndarray
    pressure: cp.ndarray
    checks: cp.ndarray

    def pack(self, xp: Any) -> cp.ndarray:
        return xp.concatenate([part.ravel() for part in self])

    @classmethod
    def unpack(cls, packed: cp.ndarray, load: cp.ndarray, pressure_size: int) -> StokesBatch:
        count = len(load)
        end = load.size + count*pressure_size
        return cls(packed[:load.size].reshape(load.shape),
                   packed[load.size:end].reshape(count, pressure_size),
                   packed[end:].reshape(count, -1))


class MHDPair(NamedTuple):
    """Two rows, each with its fields, Stokes checks and magnetic residual."""

    fields: cp.ndarray
    stokes: cp.ndarray
    magnetic: cp.ndarray

    @staticmethod
    def size(field_size: int) -> int:
        # Stokes contributes three checks. The final slot carries the
        # magnetic residual on input and physical divergence on output.
        return 2*(field_size + len(ColumnChecks._fields))

    def pack(self, xp: Any) -> cp.ndarray:
        return xp.concatenate((self.fields, self.stokes, self.magnetic[:, None]), axis=1).ravel()

    @classmethod
    def unpack(cls, packed: cp.ndarray, field_size: int) -> MHDPair:
        rows = packed.reshape(2, -1)
        return cls(rows[:, :field_size], rows[:, field_size:-1], rows[:, -1])
