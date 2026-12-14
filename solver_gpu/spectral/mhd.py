"""Resident FP64 Legendre MHD for the shared SDIRK3-mr-ccSAV driver."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import fields
from operator import matmul as product
from typing import TYPE_CHECKING

import numpy as np

from solver.spectral._mhd_fields import Axis, magnetic_divergence, project_fluxes, reconstruct
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd import LegendreMHDState
from solver.spectral.solenoidal import _finite, _size

from .model import _DeviceState, _Solution

if TYPE_CHECKING:
    import cupy as cp
    from ._mhd_stage import StageOps


class CudaLegendreMHD:
    """Static conducting walls. Upload an initial CPU projection and weak force loads."""

    def __init__(self, space: Space, nu: float, eta: float, *, linear_solver: str = 'direct',
                 force: Array | Callable[[float], Array | cp.ndarray] | None = None,
                 tolerance: float = 1.e-10, device: int = 0) -> None:
        n = _size(space, 3)
        if not all(_finite(v) and v > 0 for v in (nu, eta, tolerance)):
            raise ValueError('Expected positive finite diffusivities and tolerance')
        if linear_solver not in ('direct', 'woodbury'):
            raise ValueError('Unknown Legendre velocity solver')
        if type(device) is not int or device < 0:
            raise ValueError('Expected a nonnegative CUDA device index')
        try:
            import cupy as cp
            from ._magnetic import MagneticSolver
            from ._solenoidal import CurlStokes
            from ._woodbury_cuda import FluxExecution
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaLegendreMHD requires the gpu-fem extra') from exc

        self.space, self.nu, self.eta = space, float(nu), float(eta)
        self.modes, self.cut = n*n, 2*n*n
        self.linear_solver, self.tolerance = linear_solver, tolerance
        self._cp, self._device = cp, cp.cuda.Device(device)
        self._owner = object()
        self._closed = False
        self._force_at = force if callable(force) else None
        q = max(24, (3*(n+1)+2)//2)
        x, wx, y, wy = space.nodes(extra=q-n)

        def axis(length: float, nodes: Array) -> Axis:
            host = Axis.build(n, length, nodes)
            return Axis(*(cp.asarray(getattr(host, f.name)) for f in fields(host)))

        with self._device:
            self.X, self.Y = axis(space.lx, x), axis(space.ly, y)
            self.weight = cp.asarray(np.outer(wx, wy))
            self._force = (self._field(force) if force is not None and not callable(force)
                           else cp.zeros(3*n*n, dtype=cp.float64))
            self._magnetic = MagneticSolver(n, space.lx, space.ly)
            self._stokes = CurlStokes(space, tolerance, linear_solver)
            self._flux = FluxExecution(3*n*n)
            # Two response rows, each with three Stokes checks and one magnetic residual.
            self._pair_checks = FluxExecution(2*(3*self.modes+4))
            # Three packed MHD fields, pressure, shift, dt and response coefficient.
            self._stage_checks = FluxExecution(9*self.modes+(n+2)**2+3)

    def _field(self, z: Array | cp.ndarray) -> cp.ndarray:
        cp = self._cp
        if not isinstance(z, (np.ndarray, cp.ndarray)) or z.shape != (3*self.modes,):
            raise ValueError('Expected a packed MHD vector')
        if isinstance(z, cp.ndarray):
            if z.device.id != self._device.id or z.dtype != cp.float64 or not z.flags.c_contiguous:
                raise ValueError('Expected contiguous FP64 coefficients on this device')
            return z
        if z.dtype.kind not in 'iuf' or not np.isfinite(z).all():
            raise ValueError('Expected finite real coefficients')
        return cp.asarray(z, dtype=cp.float64, order='C', blocking=True)

    def upload_state(self, state: LegendreMHDState) -> _DeviceState:
        tables = state.u, state.v, state.a
        if any(f.shape != (self.space.size, self.space.size) for f in tables):
            raise ValueError('Incompatible CPU coefficient tables')
        return self.state(state.t, np.stack(tables).ravel(), state.r)

    def download_state(self, state: _DeviceState) -> LegendreMHDState:
        with self._device:
            u, v, a = self.vector(state).get().reshape(3, self.space.size, self.space.size)
        return LegendreMHDState(state.t, u, v, a, state.r)

    def vector(self, state: _DeviceState) -> cp.ndarray:
        if not isinstance(state, _DeviceState) or state.owner is not self._owner:
            raise ValueError('Expected a state owned by this CUDA MHD model')
        return state.velocity

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> _DeviceState:
        if not _finite(t) or not _finite(r):
            raise ValueError('Expected finite time and auxiliary scalar')
        cp = self._cp
        with self._device:
            z = self._field(velocity)
            modal, physical = self._divergences(z)
            bound = self.tolerance*(1.+cp.abs(z).max())
            if not bool(cp.isfinite(z).all() & (modal.max() <= bound) & (physical.max() <= bound)):
                raise ValueError('Nonfinite or non-solenoidal CUDA MHD state')
            return _DeviceState(t, float(r), z, cp.asarray(r, dtype=cp.float64), self._owner)

    def _sdirk3_mrsav_device(self, state: _DeviceState) -> StageOps:
        from ._mhd_stage import StageOps

        self.vector(state)
        return StageOps(self, state)

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(velocity).all())

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from .._stage_arrays import combine

        with self._device:
            return combine(*terms)

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        from .._stage_arrays import dot

        with self._device:
            return float(dot(self._field(left), self.mass(right)))

    def mass(self, z: cp.ndarray) -> cp.ndarray:
        if isinstance(z, self._cp.ndarray) and not z.flags.c_contiguous:
            z = self._cp.ascontiguousarray(z)
        z = self._field(z)
        # The magnetic mass is the scalar Dirichlet stiffness in this same basis.
        return self._cp.concatenate((self._stokes.mass(z[:self.cut]),
                                     self._stokes.stiffness(z[self.cut:])))

    def apply_K(self, z: cp.ndarray, *,
                matmul: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] = product) -> cp.ndarray:
        magnetic = self._magnetic.apply_stiffness(z[self.cut:], matmul=matmul)
        return self._cp.concatenate((self._stokes.stiffness(z[:self.cut]),
                                     (self.eta/self.nu)*magnetic))

    def sample(self, velocity: cp.ndarray) -> tuple[cp.ndarray, ...]:
        """Total u, v, Bx, By, vorticity and current on the device quadrature grid."""
        return reconstruct(velocity, self.X, self.Y)

    def _contract(self, x: cp.ndarray, field: cp.ndarray, y: cp.ndarray) -> cp.ndarray:
        """Graph-safe evaluation of x.T @ field @ y with the private BLAS handle."""
        matmul = self._flux.matmul
        return matmul(matmul(x.T, field), y)

    def _fluxes(self, velocity: cp.ndarray, gu: cp.ndarray | float = 0.,
                gv: cp.ndarray | float = 0., background: float = 0.
                ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        from ._mhd_stage import weighted_fluxes

        # Evaluate the common y contraction for all three tables in a single GEMM.
        n = self.space.size
        matmul = self._flux.matmul
        u, v, a = matmul(velocity.reshape(3*n, n), self.Y.val.T).reshape(3, n, -1)
        bx = matmul(matmul(self.X.val, velocity[self.cut:].reshape(n, n)), self.Y.grad.T)
        return weighted_fluxes(matmul(self.X.val, u), matmul(self.X.val, v), bx, matmul(self.X.grad, a),
                               self.weight, gu, gv, background)

    def nonlinear(self, velocity: cp.ndarray) -> cp.ndarray:
        return self.nonlinear_with_lifting(velocity)[0]

    def nonlinear_with_lifting(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return self._flux.run(self._assemble_flux, velocity)

    def _assemble_flux(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return project_fluxes(self.X, self.Y, *self._fluxes(velocity), contract=self._contract), 0.

    def _force_load(self, time: float) -> cp.ndarray:
        if self._force_at is None:
            return self._force
        sample = self._force_at(time)
        field = self._field(sample)
        # A callback may reuse its buffer on the next stage.
        return field.copy() if isinstance(sample, self._cp.ndarray) else field

    def _divergences(self, z: cp.ndarray, *,
                     matmul: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] = product
                     ) -> tuple[cp.ndarray, cp.ndarray]:
        """Per-column modal and quadrature norms, with separate field axes."""
        cp, n = self._cp, self.space.size
        u = self._stokes.divergence(z[..., :self.cut]).reshape(-1, n+2, n+2)
        potentials = z[..., self.cut:].reshape(-1, n, n)
        modal, physical = [], []
        for du, a in zip(u, potentials, strict=True):
            db = magnetic_divergence(a, self.X, self.Y, matmul=matmul)
            for coefficients in (du, db):
                modal.append(cp.abs(coefficients).max())
                values = matmul(matmul(self.X.polys, coefficients), self.Y.polys.T)
                physical.append(cp.abs(values).max())
        return cp.stack(modal).reshape(-1, 2), cp.stack(physical).reshape(-1, 2)

    def _responses(self, loads: cp.ndarray, mass: float, viscosity: float
                   ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        if self._closed:
            raise RuntimeError('CUDA Legendre MHD solver was closed')
        cp = self._cp
        uv, p, checks = self._stokes.solve(cp.ascontiguousarray(loads[:, :self.cut]),
                                          mass=mass, viscosity=viscosity)
        a, errors = self._magnetic.solve_checked(loads[:, self.cut:], mass, viscosity*self.eta/self.nu)
        z = cp.concatenate((uv, a), axis=1)
        if len(z) == 2:
            packed = cp.concatenate((z, checks, errors[:, None]), axis=1)
            metrics = self._pair_checks.run_packed(self._check_pair, packed.ravel()).reshape(2, 4)
        else:
            metrics = self._check_responses(z, checks, errors)
        return z, p, metrics

    def _check_pair(self, packed: cp.ndarray) -> cp.ndarray:
        rows = packed.reshape(2, -1)
        return self._check_responses(rows[:, :-4], rows[:, -4:-1], rows[:, -1],
                                     matmul=self._pair_checks.matmul).ravel()

    def _check_responses(self, z: cp.ndarray, checks: cp.ndarray, errors: cp.ndarray, *,
                         matmul: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] = product) -> cp.ndarray:
        cp = self._cp
        modal, physical = self._divergences(z, matmul=matmul)
        residual = cp.maximum(checks[:, 0], errors)
        divergence = physical.max(axis=1)
        constraint = cp.maximum(modal.max(axis=1), divergence)
        valid = ((checks[:, 2] != 0) & cp.isfinite(z).all(axis=1) & (residual <= self.tolerance)
                 & (constraint <= self.tolerance*(1+cp.abs(z).max(axis=1))))
        return cp.stack((residual, constraint, valid, divergence), axis=1)

    def solve_columns(self, columns: Sequence[cp.ndarray], *, mass: float, viscosity: float) -> list[_Solution]:
        if not columns:
            return []
        with self._device:
            loads = self._cp.stack([self._field(col) for col in columns])
            z, p, checks = self._responses(loads, mass, viscosity)
            metrics = checks.get()
            if not np.all(metrics[:, 2]):
                raise RuntimeError(f'CUDA MHD response failed: {metrics}')
            return [_Solution(z[i], p[i], float(row[0]), float(row[3])) for i, row in enumerate(metrics)]

    def solve(self, rhs: cp.ndarray, *, mass: float, viscosity: float) -> _Solution:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def diagnostics(self, state: _DeviceState) -> dict[str, float]:
        cp, w = self._cp, self.weight
        with self._device:
            z = self.vector(state)
            u, v, bx, by, omega, j = self.sample(z)
            _, div = self._divergences(z)
            values = cp.stack((.5*cp.sum(w*(u*u+v*v)), .5*cp.sum(w*(bx*bx+by*by)),
                               cp.sum(w*(self.nu*omega**2+self.eta*j**2)), div[0, 0], div[0, 1]))
            k, b, d, du, db = map(float, values.get())
        return dict(total_energy=k+b, kinetic_energy=k, magnetic_energy=b, dissipation=d,
                    divergence_inf=du, magnetic_divergence_inf=db, r=state.r)

    def performance_metrics(self) -> dict[str, int]:
        system, magnetic = self._stokes.reduced, self._magnetic
        return dict(stokes_factorizations=system.factorizations, stokes_solves=system.solves,
                    magnetic_factorizations=magnetic.factorizations, magnetic_solves=magnetic.solves)

    def close(self) -> None:
        with self._device:
            self._flux.close()
            self._pair_checks.close()
            self._stage_checks.close()
            self._stokes.reduced.close()
            self._magnetic.clear()
        self._closed = True
