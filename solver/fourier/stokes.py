"""Diagonal shifted Stokes solve in the transverse basis, retaining raw pressure."""
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .solenoidal import SolenoidalBasis
from .space import ComplexArray, FourierSpace, RealArray


@dataclass
class FourierSolution:
    velocity: ComplexArray
    pressure: ComplexArray
    residual: float
    divergence_inf: float


class FourierStokes:
    def __init__(self, space: FourierSpace, tolerance: float = 1e-10) -> None:
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Stokes tolerance must be finite and positive')
        self.space = space
        self.basis = SolenoidalBasis(space)
        self.tolerance = tolerance
        self.rhs_count = 0

    def solve_coordinates(self, columns: Sequence[ComplexArray], *, mass: float,
                          viscosity: float) -> list[FourierSolution]:
        """Split full vector loads and return one velocity coordinate per mode."""
        return self._solve(columns, mass, viscosity, coordinates=True)

    def solve_columns(self, columns: Sequence[ComplexArray], *, mass: float,
                      viscosity: float) -> list[FourierSolution]:
        """Return both velocity components for callers working with vector spectra."""
        return self._solve(columns, mass, viscosity, coordinates=False)

    def _solve(self, columns: Sequence[ComplexArray], mass: float, viscosity: float, *,
               coordinates: bool) -> list[FourierSolution]:
        if not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0 \
                or mass+viscosity == 0:
            raise ValueError('Nonnegative, nonzero shifted Stokes coefficients required')
        if not columns:
            raise ValueError('At least one Stokes RHS required')
        denominator = mass+viscosity*self.space.k2
        if mass == 0:
            denominator[0, 0] = 1.
        results = [self._column(column, denominator, steady=mass == 0, coordinates=coordinates)
                   for column in columns]
        self.rhs_count += len(columns)
        return results

    def _column(self, rhs: ComplexArray, denominator: RealArray, *,
                steady: bool, coordinates: bool) -> FourierSolution:
        s = self.space
        rhs = np.asarray(rhs, dtype=np.complex128)
        if rhs.ndim != 3:
            raise ValueError('Expected a vector spectrum for each Stokes RHS')
        z, pressure = self.basis.split_load(rhs)
        rhs_scale = 1+float(np.max(np.abs(rhs)))
        if steady:
            if np.max(np.abs(rhs[:, 0, 0])) > 1e-13*rhs_scale:
                raise ValueError('Steady periodic Stokes requires zero-mean forcing')
            z[0, 0, 0] = 0.
        z /= denominator

        # Check both momentum components, including the discarded longitudinal load.
        velocity = self.basis._expand(z)
        defect = denominator*velocity+s.gradient(pressure)-rhs
        residual = float(np.max(np.abs(defect)))/rhs_scale
        divergence = float(np.max(np.abs(s.to_physical(s.divergence(velocity)))))
        # The velocity scale is at least one. Only borderline columns need its FFT.
        scale = 1.
        if divergence > self.tolerance:
            scale += float(np.max(np.abs(s.to_physical(velocity))))
        if not np.isfinite([residual, divergence, scale]).all() \
                or residual > self.tolerance or divergence > self.tolerance*scale:
            raise RuntimeError('Fourier Stokes momentum/divergence check failed')
        return FourierSolution(z if coordinates else velocity, pressure, residual, divergence)

    def solve(self, rhs: ComplexArray, *, mass: float, viscosity: float) -> FourierSolution:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]
