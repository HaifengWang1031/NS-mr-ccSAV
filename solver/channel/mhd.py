"""Pressure-driven channel MHD with an imposed normal field and ordinary SDIRK3.

The evolved scalar is the homogeneous part alpha of the magnetic potential a.
With B=(-a_z, a_x) and j=-Delta_h a=K_alpha alpha, induction is
-c P(a)u - eta K_alpha alpha and the Lorentz force is +m P(a)^T j, where
P(a)u interpolates free velocities to interior vertices and dots them with
centered differences of a. Using the same P in both equations cancels their
work in the area-weighted kinetic plus (m/c)-weighted magnetic energy.
"""
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from pyfftw.interfaces.scipy_fft import irfft, rfft
from scipy import fft as scipy_fft
from scipy.fft import dst, idst

from ..core import Stage
from ..mac.grid import Array
from ..mac.stokes import StokesResult
from ..model import SolveResult
from .fft_stokes import FFTStokes
from .grid import ChannelGrid
from .kernels import convection, divergence
from .model import ChannelModel


@dataclass(frozen=True)
class ChannelMHDState:
    t: float
    u: Array
    v: Array
    alpha: Array
    r: float = 0.


def _midline(field: Array) -> Array:
    mid = len(field)//2
    return field[mid] if len(field) % 2 else .5*(field[mid-1]+field[mid])


class ChannelMHD:
    """One streamwise wavelength; ChannelGrid y is measured from the lower wall."""

    def __init__(self, grid: ChannelGrid, *, kappa: float, beta: float, epsilon: float,
                 Q: float, drive: float = 1., wall_amplitude: float = 1.,
                 workers: int | None = None) -> None:
        if not np.isfinite([kappa, beta, epsilon, Q, drive, wall_amplitude]).all() \
                or min(kappa, beta, epsilon, Q) <= 0:
            raise ValueError('Require finite channel MHD parameters and positive kappa, beta, epsilon, Q')
        if not np.isclose(kappa*grid.lx, 2*np.pi, rtol=64*np.finfo(float).eps, atol=0.):
            raise ValueError('Channel MHD requires a streamwise domain of one magnetic wavelength')
        self.grid = grid
        self.kappa, self.beta, self.epsilon, self.Q = kappa, beta, epsilon, Q
        self.drive, self.wall_amplitude = drive, wall_amplitude
        self.nu, self.eta = epsilon, 1/beta
        self.c, self.m = self.eta/kappa, kappa/Q
        self._magnetic_weight = self.m/self.c
        self._diffusivity_ratio = self.eta/self.nu
        self._tolerance = 1e-10
        self._velocity = ChannelModel(grid, self.nu, backend='fft', tolerance=self._tolerance, workers=workers)
        self._workers = 1 if workers is None else workers
        self._rfft, self._irfft = (rfft, irfft) if workers is None else (scipy_fft.rfft, scipy_fft.irfft)
        self._alpha_shape = (grid.ny-1, grid.nx)
        self._size = grid.size+grid.nv
        # The homogeneous vertex Laplacian has the same stencil as the free v block.
        self._k_alpha = self._velocity.ops.K[grid.nu:, grid.nu:].tocsr()
        sin_x = np.sin(np.pi*np.arange(grid.nx//2+1)/grid.nx)/grid.hx
        sin_y = np.sin(np.pi*np.arange(1, grid.ny)/(2*grid.ny))/grid.hy
        self._alpha_modes = 4*(sin_y[:, None]**2+sin_x**2)
        self._alpha_shift: tuple[float, float, Array] | None = None

        # The x sine is an eigenvector of -D_xx. The z profile solves the exact
        # three-point harmonic recurrence, evaluated without growing exponentials.
        theta = 2*np.arcsinh(grid.hy*sin_x[1])
        rows = np.arange(grid.ny+1)
        profile = (np.exp(-theta*rows)+np.exp(-theta*(grid.ny-rows)))/(1+np.exp(-theta*grid.ny))
        wall = (wall_amplitude/kappa)*np.sin(kappa*grid.hx*np.arange(grid.nx))
        self._lifting = np.empty((grid.ny+1, grid.nx+1))
        self._lifting[:, :-1] = profile[:, None]*wall
        self._lifting[:, -1] = self._lifting[:, 0]
        bg_x, bg_z = self._curl(self._lifting)
        bg_x_free = bg_x[:, :-1]
        # Normal faces on a wall count half a cell; the duplicate x endpoint counts zero.
        bg_z_weighted = np.sum(bg_z[1:-1]**2)+.5*(np.dot(bg_z[0], bg_z[0])+np.dot(bg_z[-1], bg_z[-1]))
        self._background_energy = .5*self._magnetic_weight*grid.area*(np.sum(bg_x_free**2)+bg_z_weighted)

        load = np.zeros(self._size)
        load[:grid.nu] = drive
        load.flags.writeable = False
        self.force: Callable[[float], Array] = lambda t: load

    def initial(self) -> ChannelMHDState:
        return self.state(0., np.zeros(self._size))

    def _split(self, fields: Array) -> tuple[Array, Array]:
        if fields.shape != (self._size,):
            raise ValueError('Incorrect packed channel MHD shape')
        return fields[:self.grid.size], fields[self.grid.size:].reshape(self._alpha_shape)

    def _check_alpha(self, alpha: Array) -> None:
        if alpha.shape != self._alpha_shape or np.iscomplexobj(alpha) or not np.isfinite(alpha).all():
            raise ValueError('Require real, finite magnetic perturbation at independent interior vertices')

    def vector(self, state: ChannelMHDState) -> Array:
        self._check_alpha(state.alpha)
        return np.concatenate((self.grid.pack(state.u, state.v), state.alpha.ravel()))

    def state(self, t: float, velocity: Array, r: float = 0.) -> ChannelMHDState:
        flow, alpha = self._split(velocity)
        u, v = self.grid.unpack(flow)
        self._check_alpha(alpha)
        return ChannelMHDState(t, u, v, alpha.copy(), r)

    def _potential(self, alpha: Array) -> Array:
        a = self._lifting.copy()
        a[1:-1, :-1] += alpha
        a[1:-1, -1] = a[1:-1, 0]
        return a

    def magnetic_potential(self, alpha: Array) -> Array:
        """Full vertex potential, with the prescribed walls and duplicate x endpoint."""
        self._check_alpha(alpha)
        return self._potential(alpha)

    def _curl(self, a: Array) -> tuple[Array, Array]:
        return -np.diff(a, axis=0)/self.grid.hy, np.diff(a, axis=1)/self.grid.hx

    def magnetic_field(self, alpha: Array) -> tuple[Array, Array]:
        """Return MAC Bx and Bz, including the nonzero prescribed Bz on each wall."""
        return self._curl(self.magnetic_potential(alpha))

    def _current(self, alpha: Array) -> Array:
        return (self._k_alpha@alpha.ravel()).reshape(self._alpha_shape)

    def current(self, alpha: Array) -> Array:
        """Return the unscaled interior current j=-Delta_h a; the lift is harmonic."""
        self._check_alpha(alpha)
        return self._current(alpha)

    def _gradient(self, alpha: Array) -> tuple[Array, Array]:
        a = self._potential(alpha)
        ax = np.empty(self._alpha_shape)
        np.subtract(a[1:-1, 2:], a[1:-1, :-2], out=ax[:, 1:])
        ax[:, 0] = a[1:-1, 1]-a[1:-1, -2]
        ax *= .5/self.grid.hx
        az = (a[2:, :-1]-a[:-2, :-1])*(.5/self.grid.hy)
        return ax, az

    @staticmethod
    def _advection(u: Array, v: Array, ax: Array, az: Array) -> Array:
        # u and v here are independent faces, with v on interior y rows only.
        vz = v+np.roll(v, 1, axis=1)
        return .5*(ax*(u[:-1]+u[1:])+az*vz)

    def nonlinear(self, velocity: Array) -> Array:
        """SDIRK subtracts this load: (c N_NS - m P(a)^T j, c P(a)u)."""
        flow, alpha = self._split(velocity)
        g = self.grid
        u, v = g.unpack(flow)
        cu, cv = convection(u, v, g.hx, g.hy)
        ax, az = self._gradient(alpha)
        j = self._current(alpha)
        load = np.empty(self._size)
        flow_load, induction = self._split(load)
        np.multiply(self.c, self._advection(u[:, :-1], v[1:-1], ax, az), out=induction)
        lu = flow_load[:g.nu].reshape(g.ny, g.nx)
        lv = flow_load[g.nu:].reshape(self._alpha_shape)
        np.multiply(self.c, cu[:, :-1], out=lu)
        np.multiply(self.c, cv[1:-1], out=lv)

        # Transpose of the interpolation above: scatter each vertex half to its
        # two free adjacent faces, wrapping the left v face around the period.
        j *= .5*self.m
        ax *= j
        az *= j
        lu[:-1] -= ax
        lu[1:] -= ax
        lv -= az
        lv[:, :-1] -= az[:, 1:]
        lv[:, -1] -= az[:, 0]
        return load

    def nonlinear_with_lifting(self, velocity: Array) -> tuple[Array, float]:
        # The fixed magnetic lift already participates inside P(a) in both blocks.
        return self.nonlinear(velocity), 0.

    def combine(self, *terms: tuple[float, Array]) -> Array:
        coefficient, field = terms[0]
        total = np.multiply(coefficient, field)
        for coefficient, field in terms[1:]:
            total += coefficient*field
        return total

    def apply_K(self, velocity: Array) -> Array:
        flow, alpha = self._split(velocity)
        out = np.empty(self._size)
        ku, ka = self._split(out)
        ku[:] = self._velocity.apply_K(flow)
        # The shared scheme multiplies the entire result by nu.
        np.multiply(self._diffusivity_ratio, self._current(alpha), out=ka)
        return out

    def apply_G(self, pressure: Array) -> Array:
        grad = np.zeros(self._size)
        grad[:self.grid.size] = self._velocity.apply_G(pressure)
        return grad

    def apply_D(self, velocity: Array) -> Array:
        flow, _ = self._split(velocity)
        return self._velocity.apply_D(flow)

    def inner(self, left: Array, right: Array) -> float:
        ul, al = self._split(left)
        ur, ar = self._split(right)
        return self.grid.area*float(np.dot(ul, ur)+self._magnetic_weight*np.vdot(al, self._current(ar)))

    def max_abs(self, field: Array) -> float:
        return self._velocity.max_abs(field)

    def physical_divergence_inf(self, velocity: Array) -> float:
        flow, alpha = self._split(velocity)
        bx, bz = self._curl(self._potential(alpha))
        return max(self._velocity.physical_divergence_inf(flow), self._face_divergence_inf(bx, bz))

    def _face_divergence_inf(self, x: Array, z: Array) -> float:
        return self.max_abs(divergence(x, z, self.grid.hx, self.grid.hy))

    def _stage_divergences(self, velocity: Array, velocity_continuity: float) -> tuple[float, float]:
        flow, alpha = self._split(velocity)
        g = self.grid
        bx, bz = self._curl(self._potential(alpha))
        physical_u = self._velocity.physical_divergence_inf(flow)
        physical_b = self._face_divergence_inf(bx, bz)
        magnetic = np.empty(g.size)
        magnetic[:g.nu].reshape(g.ny, g.nx)[:] = bx[:, :-1]
        magnetic[g.nu:].reshape(self._alpha_shape)[:] = bz[1:-1]
        db = self._velocity.apply_D(magnetic).reshape(g.ny, g.nx)
        # The algebraic D covers free faces only. Restore both imposed wall fluxes.
        db[0] -= bz[0]/g.hy
        db[-1] += bz[-1]/g.hy
        magnetic_continuity = self.max_abs(db)
        u_limit = self._tolerance*(1+self.max_abs(flow))
        b_limit = self._tolerance*(1+max(self.max_abs(bx), self.max_abs(bz)))
        if not (physical_u <= u_limit and velocity_continuity <= u_limit
                and physical_b <= b_limit and magnetic_continuity <= b_limit):
            raise RuntimeError(f'Channel MHD divergence check failed: '
                               f'u physical={physical_u:.3e}, algebraic={velocity_continuity:.3e}; '
                               f'B physical={physical_b:.3e}, algebraic={magnetic_continuity:.3e}')
        return max(physical_u, physical_b), max(velocity_continuity, magnetic_continuity)

    def stage_divergences(self, velocity: Array) -> tuple[float, float]:
        return self._stage_divergences(velocity, self.max_abs(self.apply_D(velocity)))

    def _solve_alpha(self, rhs: Array, mass: float, diffusivity: float) -> Array:
        cached = self._alpha_shift
        if cached is None or (mass, diffusivity) != cached[:2]:
            diagonal = mass+diffusivity*self._alpha_modes
            np.reciprocal(diagonal, out=diagonal)
            cached = self._alpha_shift = mass, diffusivity, diagonal
        modal = self._rfft(dst(rhs, type=1, axis=-2, norm='ortho', workers=self._workers),
                           axis=-1, norm='ortho', workers=self._workers)
        modal *= cached[2]
        rows = self._irfft(modal, n=self.grid.nx, axis=-1, norm='ortho', workers=self._workers)
        return idst(rows, type=1, axis=-2, norm='ortho', overwrite_x=True, workers=self._workers)

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult:
        return next(self._solve_columns((rhs,), mass, viscosity))

    def solve_columns(self, columns: Sequence[Array], *, mass: float,
                      viscosity: float) -> list[SolveResult]:
        return list(self._solve_columns(columns, mass, viscosity))

    def _solve_columns(self, columns: Sequence[Array], mass: float, viscosity: float) -> Iterator[StokesResult]:
        if not columns:
            return
        flows, alphas = zip(*(self._split(rhs) for rhs in columns))
        alpha_rhs = alphas[0][None, ...] if len(columns) == 1 else np.stack(alphas)
        if np.iscomplexobj(alpha_rhs) or not np.isfinite(alpha_rhs).all():
            raise ValueError('Invalid channel magnetic RHS')
        backend = self._velocity.backend
        assert isinstance(backend, FFTStokes)
        flow_rhs = flows[0] if len(columns) == 1 else np.column_stack(flows)
        velocity = backend.solve_columns(flow_rhs, mass=mass, viscosity=viscosity)
        diffusivity = viscosity*self._diffusivity_ratio
        alpha = self._solve_alpha(alpha_rhs, mass, diffusivity)
        for k, flow in enumerate(velocity):
            packed = np.empty(self._size)
            packed[:self.grid.size] = flow.velocity
            field = packed[self.grid.size:].reshape(self._alpha_shape)
            field[:] = alpha[k]
            source = alpha_rhs[k]
            # Check the original Dirichlet stencil and both full divergences per column.
            defect = mass*field+diffusivity*self._current(field)-source
            residual = self.max_abs(defect)/(1+self.max_abs(source))
            if not residual <= self._tolerance:
                raise RuntimeError(f'Channel magnetic shifted solve residual={residual:.3e}')
            physical, _ = self._stage_divergences(packed, flow.divergence_inf)
            yield StokesResult(packed, flow.pressure, max(residual, flow.residual), physical)

    def stage(self, pressure: Array, residual: float, divergence_inf: float, r: float = 0.,
              candidates: Sequence[float] = (), root_residuals: Sequence[float] = (),
              scalar_residual: float = 0., *, continuity_residual: float = float('nan')) -> Stage:
        return self._velocity.stage(pressure, residual, divergence_inf, r, candidates, root_residuals,
                                    scalar_residual, continuity_residual=continuity_residual)

    @staticmethod
    def _centerline(bx: Array, bz: Array) -> tuple[Array, Array]:
        row = _midline(bx)
        return .5*(row[:-1]+row[1:]), _midline(bz)

    def centerline(self, alpha: Array) -> tuple[Array, Array]:
        """Return Bx and Bz at the z centerline, both at the x cell centers."""
        return self._centerline(*self.magnetic_field(alpha))

    def diagnostics(self, state: ChannelMHDState) -> dict[str, float]:
        """Energies, powers and dissipations are volume integrals per unit span.

        Mean accelerations and core observables are not volume integrals. The core
        magnetic energy is the x-mean of Bx²+Bz² with no energy prefactor.
        """
        g = self.grid
        flow = g.pack(state.u, state.v)
        j = self.current(state.alpha)
        bx, bz = self._curl(self._potential(state.alpha))
        bx_core, bz_core = self._centerline(bx, bz)
        ax, az = self._gradient(state.alpha)
        u = state.u[:, :-1]
        bulk_u = float(u.mean())
        kinetic = .5*g.inner(flow, flow)
        magnetic_perturbation = .5*self._magnetic_weight*g.area*float(np.vdot(state.alpha, j))
        magnetic = self._background_energy+magnetic_perturbation
        viscous = self.nu*g.inner(flow, self._velocity.apply_K(flow))
        ohmic = self._magnetic_weight*self.eta*g.area*float(np.vdot(j, j))
        # The transfer uses the same vertex interpolation as the full nonlinear load.
        lorentz_power = self.m*g.area*float(np.vdot(j, self._advection(u, state.v[1:-1], ax, az)))
        # Summing the transpose in x gives one j*a_x per interior vertex. Divide by
        # the whole cross-section area, not by the number of interior vertices.
        mean_lorentz = self.m*float(np.vdot(j, ax))/(g.nx*g.ny)
        # The odd tangential ghost values leave precisely twice each wall-adjacent
        # velocity when the positive viscous stencil is summed over all free u faces.
        mean_viscous = -2*self.nu*float(u[0].mean()+u[-1].mean())/(g.hy*g.ly)
        return {'r': state.r,
                'mean_flow_rate': g.ly*bulk_u,
                'centerline_velocity': float(_midline(u).mean()),
                'core_magnetic_energy': float(np.mean(bx_core**2+bz_core**2)),
                'core_normal_rms': float(np.sqrt(np.mean(bz_core**2))),
                'mean_lorentz_x': mean_lorentz,
                'mean_viscous_x': mean_viscous,
                'magnetic_divergence_inf': self._face_divergence_inf(bx, bz),
                'divergence_inf': self._face_divergence_inf(state.u, state.v),
                'kinetic_energy_integral': kinetic,
                'magnetic_energy_integral': magnetic,
                'background_magnetic_energy_integral': self._background_energy,
                'perturbation_magnetic_energy_integral': magnetic_perturbation,
                'total_energy_integral': kinetic+magnetic,
                'drive_power_integral': self.drive*bulk_u*g.lx*g.ly,
                'lorentz_power_integral': lorentz_power,
                'viscous_dissipation_integral': viscous,
                'ohmic_dissipation_integral': ohmic,
                'total_dissipation_integral': viscous+ohmic}
