"""Resident Legendre MHD with a smooth lid and fixed vertical magnetic flux."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from solver.spectral._mhd_fields import project_fluxes
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd_lid import lid_diffusion, lid_fields, lid_strain, magnetic_traction, total_fields
from solver.spectral.solenoidal import _finite
from solver.spectral.solenoidal_lifting import SolenoidalLid

from .mhd import CudaLegendreMHD

if TYPE_CHECKING:
    import cupy as cp


class CudaLegendreMHDLid(CudaLegendreMHD):
    """Store homogeneous coefficients. Sample total fields and retain SAV lift work on device."""

    def __init__(self, space: Space, nu: float, eta: float, *, vertical_field: float,
                 lid: SolenoidalLid | None = None,
                 force: Array | Callable[[float], Array | cp.ndarray] | None = None,
                 linear_solver: str = 'direct', tolerance: float = 1.e-10, device: int = 0) -> None:
        if not _finite(vertical_field):
            raise ValueError('Expected a finite vertical magnetic field')
        if lid is None:
            lid = SolenoidalLid(space)
        if not isinstance(lid, SolenoidalLid) or lid.space != space:
            raise ValueError('Expected a SolenoidalLid on the same space')
        super().__init__(space, nu, eta, force=force, linear_solver=linear_solver,
                         tolerance=tolerance, device=device)
        self.lid, self.vertical_field = lid, float(vertical_field)
        x, _, y, _ = space.nodes(extra=self.X.val.shape[0]-space.size)
        with self._device:
            cp = self._cp
            u, v, omega = lid_fields(lid, x, y)
            self._lift = cp.asarray(u), cp.asarray(v), cp.asarray(omega)
            normal, shear = lid_strain(lid, x, y)
            self._strain = cp.asarray(normal), cp.asarray(shear)
            self._traction = magnetic_traction(self.X, self.Y, self.weight, self._lift[0],
                                               *self._strain, self.vertical_field)
            self._lid_diffusion = cp.asarray(lid_diffusion(lid, nu))
            if self._force_at is None:
                self._force = self._force - self._lid_diffusion
            self._graphs.record_ready()

    def _force_load(self, time: float) -> cp.ndarray:
        if self._force_at is None:
            return self._force
        # Subtraction also snapshots callbacks returning the same array at each time.
        return self._field(self._force_at(time)) - self._lid_diffusion

    def sample(self, velocity: cp.ndarray) -> tuple[cp.ndarray, ...]:
        return total_fields(super().sample(velocity), self._lift, self.vertical_field)

    def _assemble_flux(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        from ._mhd_stage import lid_volume_work

        normal, shear, emf = self._fluxes(velocity, self._lift[0], self._lift[1], self.vertical_field)
        volume = self._cp.sum(lid_volume_work(normal, shear, *self._strain))
        wall = self._cp.sum(self._traction*velocity[self.cut:])
        return project_fluxes(self.X, self.Y, normal, shear, emf, contract=self._contract), volume+wall
