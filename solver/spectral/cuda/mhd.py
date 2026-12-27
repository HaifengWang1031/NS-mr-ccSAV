"""Resident FP64 Legendre MHD for the shared SDIRK3-mr-ccSAV driver."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import fields
from operator import matmul as product
from typing import TYPE_CHECKING

import numpy as np

from solver.column_checks import ColumnChecks
from solver.spectral._mhd_fields import Axis, magnetic_divergence, project_fluxes, reconstruct
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd import LegendreMHDState
from solver.spectral.solenoidal import _finite, _size

from solver.cuda.state import DeviceSolution, LegendreState
from ._layout import MHDPair, StageFields

if TYPE_CHECKING:
    import cupy as cp

    from solver.schemes.device_stage import DeviceStage


class CudaLegendreMHD:
    """Static conducting walls. Upload an initial CPU projection and weak force loads."""

    def __init__(self, space: Space, nu: float, eta: float, *, linear_solver: str = 'direct',
                 force: Array | Callable[[float], Array | cp.ndarray] | None = None,
                 tolerance: float = 1.e-10, device: int = 0,
                 background_bx: float = 0., background_by: float = 0.,
                 velocity_stiffness_scale: Array | None = None) -> None:
        n = _size(space, 3)
        if not all(_finite(v) and v > 0 for v in (nu, eta, tolerance)):
            raise ValueError('Expected positive finite diffusivities and tolerance')
        if not all(_finite(v) for v in (background_bx, background_by)):
            raise ValueError('Expected finite uniform background magnetic field')
        if linear_solver not in ('direct', 'woodbury'):
            raise ValueError('Unknown Legendre velocity solver')
        if velocity_stiffness_scale is not None:
            scale = np.asarray(velocity_stiffness_scale)
            if (scale.shape != (n,) or scale.dtype.kind not in 'iuf' or not np.isfinite(scale).all()
                    or np.any(scale <= 0)):
                raise ValueError('Expected n positive finite 1-D velocity stiffness weights')
            if linear_solver != 'direct':
                raise ValueError('Weighted velocity stiffness requires the direct linear solver')
            scale = scale.astype(np.float64, copy=True)
            scale.setflags(write=False)
        else:
            scale = None
        if type(device) is not int or device < 0:
            raise ValueError('Expected a nonnegative CUDA device index')
        try:
            import cupy as cp

            from ._field_graphs import FieldGraphs
            from ._magnetic import MagneticSolver
            from ._solenoidal import CurlStokes
            from ._stokes import VelocityForms
        except (ImportError, OSError) as exc:
            raise RuntimeError('CudaLegendreMHD requires the gpu-fem extra') from exc

        self.space, self.nu, self.eta = space, float(nu), float(eta)
        self.background_bx, self.background_by = float(background_bx), float(background_by)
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
            self._physical_velocity = VelocityForms(space)
            self._stokes = CurlStokes(space, tolerance, linear_solver, stiffness_scale=scale)
            self._graphs = FieldGraphs(
                3*self.modes, pair_size=MHDPair.size(3*self.modes),
                stage_size=StageFields.size(3*self.modes, (n+2)**2),
            )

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

    def upload_state(self, state: LegendreMHDState) -> LegendreState:
        tables = state.u, state.v, state.a
        if any(f.shape != (self.space.size, self.space.size) for f in tables):
            raise ValueError('Incompatible CPU coefficient tables')
        return self.state(state.t, np.stack(tables).ravel(), state.r)

    def download_state(self, state: LegendreState) -> LegendreMHDState:
        with self._device:
            u, v, a = self.vector(state).get().reshape(3, self.space.size, self.space.size)
        return LegendreMHDState(state.t, u, v, a, state.r)

    def vector(self, state: LegendreState) -> cp.ndarray:
        if not isinstance(state, LegendreState) or state.owner is not self._owner:
            raise ValueError('Expected a state owned by this CUDA MHD model')
        return state.velocity

    def state(self, t: float, velocity: cp.ndarray, r: float = 0.) -> LegendreState:
        if not _finite(t) or not _finite(r):
            raise ValueError('Expected finite time and auxiliary scalar')
        cp = self._cp
        with self._device:
            z = self._field(velocity)
            modal, physical = self._divergences(z)
            bound = self.tolerance*(1.+cp.abs(z).max())
        # Raw modal coefficients are diagnostics for the curl reconstruction;
        # acceptance uses full Gauss-point physical divergence. The scaled
        # modal roundoff check was already performed by each linear response.
        if not bool(cp.isfinite(z).all() & cp.isfinite(modal).all() & (physical.max() <= bound)):
            raise ValueError(f'Nonfinite or non-solenoidal CUDA MHD state: '
                             f'physical divergence={float(physical.max()):.3e}, '
                             f'modal={float(modal.max()):.3e}')
        return LegendreState(t, float(r), z, cp.asarray(r, dtype=cp.float64), self._owner)

    def _sdirk3_mrsav_device(self, state: LegendreState) -> DeviceStage:
        from ._mhd_stage import StageOps

        self.vector(state)
        return StageOps(self, state)

    def _finite_velocity(self, velocity: cp.ndarray) -> bool:
        with self._device:
            return bool(self._cp.isfinite(velocity).all())

    def combine(self, *terms: tuple[float, cp.ndarray]) -> cp.ndarray:
        from solver.cuda.stage_arrays import combine

        with self._device:
            return combine(*terms)

    def inner(self, left: cp.ndarray, right: cp.ndarray) -> float:
        from solver.cuda.stage_arrays import dot

        with self._device:
            return float(dot(self._field(left), self.mass(right)))

    def mass(self, z: cp.ndarray) -> cp.ndarray:
        if isinstance(z, self._cp.ndarray) and not z.flags.c_contiguous:
            z = self._cp.ascontiguousarray(z)
        z = self._field(z)
        # The magnetic mass is the *physical* scalar Dirichlet stiffness in this
        # basis. Keep it separate from the effective velocity stiffness: SVV
        # enters diffusion only and must not alter energy/error inner products.
        return self._cp.concatenate((self._stokes.mass(z[:self.cut]),
                                     self._physical_velocity.stiffness(z[self.cut:])))

    def apply_K(self, z: cp.ndarray, *,
                matmul: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] = product) -> cp.ndarray:
        magnetic = self._magnetic.apply_stiffness(z[self.cut:], matmul=matmul)
        return self._cp.concatenate((self._stokes.stiffness(z[:self.cut]),
                                     (self.eta/self.nu)*magnetic))

    def sample(self, velocity: cp.ndarray) -> tuple[cp.ndarray, ...]:
        """Total u, v, Bx, By, vorticity and current on the device quadrature grid."""
        u, v, bx, by, omega, j = reconstruct(velocity, self.X, self.Y)
        return (u, v, bx + self.background_bx, by + self.background_by, omega, j)

    def _contract(self, x: cp.ndarray, field: cp.ndarray, y: cp.ndarray) -> cp.ndarray:
        """Graph-safe evaluation of x.T @ field @ y with the private BLAS handle."""
        matmul = self._graphs.matmul
        return matmul(matmul(x.T, field), y)

    def _fluxes(self, velocity: cp.ndarray, gu: cp.ndarray | float = 0.,
                gv: cp.ndarray | float = 0., background: float = 0.,
                background_x: float = 0.
                ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        from ._mhd_stage import weighted_fluxes

        # Evaluate the common y contraction for all three tables in a single GEMM.
        n = self.space.size
        matmul = self._graphs.matmul
        u, v, a = matmul(velocity.reshape(3*n, n), self.Y.val.T).reshape(3, n, -1)
        bx = matmul(matmul(self.X.val, velocity[self.cut:].reshape(n, n)), self.Y.grad.T)
        return weighted_fluxes(matmul(self.X.val, u), matmul(self.X.val, v), bx, matmul(self.X.grad, a),
                               self.weight, gu, gv, background, background_x)

    def nonlinear(self, velocity: cp.ndarray) -> cp.ndarray:
        return self.nonlinear_with_lifting(velocity)[0]

    def nonlinear_with_lifting(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        return self._graphs.flux(self._assemble_flux, velocity)

    def _assemble_flux(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        flux = self._fluxes(velocity, background=self.background_by, background_x=self.background_bx)
        return project_fluxes(self.X, self.Y, *flux, contract=self._contract), 0.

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
            pair = MHDPair(z, checks, errors)
            metrics = self._graphs.run('pair', self._check_pair, pair.pack(cp)).reshape(2, -1)
        else:
            metrics = self._check_responses(z, checks, errors)
        return z, p, metrics

    def _check_pair(self, packed: cp.ndarray) -> cp.ndarray:
        pair = MHDPair.unpack(packed, 3*self.modes)
        return self._check_responses(*pair, matmul=self._graphs.matmul).ravel()

    def _check_responses(self, z: cp.ndarray, checks: cp.ndarray, errors: cp.ndarray, *,
                         matmul: Callable[[cp.ndarray, cp.ndarray], cp.ndarray] = product) -> cp.ndarray:
        cp = self._cp
        _, physical = self._divergences(z, matmul=matmul)
        stokes = ColumnChecks.from_rows(checks)
        residual = cp.maximum(stokes.residual, errors)
        divergence = physical.max(axis=1)
        divergence_ratio = divergence/(self.tolerance*(1+cp.abs(z).max(axis=1)))
        constraint = cp.maximum(stokes.constraint, divergence_ratio)
        # Individual SAV response columns can be much larger than their final
        # linear combination. Their Gauss-point divergence is retained in
        # ``constraint``/``divergence`` for diagnostics, while the actual stage
        # field is hard-checked after combination in StageOps._check_fields.
        valid = ((stokes.valid != 0) & cp.isfinite(z).all(axis=1)
                 & cp.isfinite(divergence) & (residual <= self.tolerance))
        return ColumnChecks(residual, constraint, valid, divergence).rows(cp)

    def solve_columns(self, columns: Sequence[cp.ndarray], *, mass: float, viscosity: float) -> list[DeviceSolution]:
        if not columns:
            return []
        with self._device:
            loads = self._cp.stack([self._field(col) for col in columns])
            z, p, checks = self._responses(loads, mass, viscosity)
            metrics = checks.get()
            batch = ColumnChecks.from_rows(metrics)
            if not batch.valid.all():
                raise RuntimeError(f'CUDA MHD response failed: {metrics}')
            return [DeviceSolution(z[i], p[i], float(batch.residual[i]), float(batch.divergence[i]))
                    for i in range(len(z))]

    def solve(self, rhs: cp.ndarray, *, mass: float, viscosity: float) -> DeviceSolution:
        return self.solve_columns([rhs], mass=mass, viscosity=viscosity)[0]

    def diagnostics(self, state: LegendreState) -> dict[str, float]:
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
            self._graphs.close()
            self._stokes.reduced.close()
            self._magnetic.clear()
        self._closed = True
