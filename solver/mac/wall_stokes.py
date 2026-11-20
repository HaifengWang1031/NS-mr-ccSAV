"""No-slip MAC Stokes solve by free-slip diagonalization and wall-space CG."""
from collections.abc import Callable
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from ._wall_preconditioner import _cross_action, _curl_edges, _pressure_edges, _wall_matrix
from .grid import Array, MACGrid
from .stokes import StokesResult
from .tensor_stokes import TensorStokes, _tensor_basis, _transform


class WallReducedStokes(TensorStokes):
    """Solve the original no-slip equations using only tangential traces in CG.

    The most recent exact (mass, viscosity) wall system is reused. FFT workers
    apply to transforms outside CG; no full-grid transform is needed in CG.
    """

    def __init__(self, grid: MACGrid, *, tolerance: float = 1e-9,
                 krylov_tolerance: float = 1e-12, max_iterations: int = 100,
                 fft_workers: int | None = None) -> None:
        start = perf_counter()
        super().__init__(grid, tolerance=tolerance, krylov_tolerance=krylov_tolerance,
                         max_iterations=max_iterations, fft_workers=fft_workers)
        nx, ny = grid.nx, grid.ny
        self._u_basis = _tensor_basis((ny, nx-1), (grid.hy, grid.hx), ('dct2', 'dst1'))
        self._v_basis = _tensor_basis((ny-1, nx), (grid.hy, grid.hx), ('dst1', 'dct2'))
        self._px, self._py = _pressure_edges(nx), _pressure_edges(ny)
        self._cx, self._cy = _curl_edges(nx, grid.hx), _curl_edges(ny, grid.hy)
        eigen = self._pressure_basis.eigenvalues
        self._sx = np.sqrt(eigen[0, 1:])[None, :, None]
        self._sy = np.sqrt(eigen[1:, 0])[:, None, None]
        self._poisson = np.zeros_like(eigen)
        np.divide(1., eigen, out=self._poisson, where=eigen != 0)
        self._wall_system: tuple[LinearOperator, LinearOperator] | None = None
        self._shift: tuple[float, float] | None = None
        self.setup_seconds = perf_counter()-start

    def _prepare_shift(self, mass: float, viscosity: float) -> None:
        key = mass, viscosity
        if key == self._shift:
            return
        g = self.ops.grid
        lam = self._pressure_basis.eigenvalues[1:, 1:]
        self._weight = 1 / (lam * (mass + viscosity*lam))
        if viscosity > 0:
            scaled = viscosity*self._weight
            ub = _wall_matrix(self._cy, scaled, g.hy)
            vb = _wall_matrix(self._cx, scaled.T, g.hx)
            ui, vi = np.linalg.inv(ub), np.linalg.inv(vb)
            size = 2*(g.nx+g.ny-2)

            def apply(x: Array, u_blocks: Array, v_blocks: Array, cross: bool) -> Array:
                u, v = self._split_edges(x)
                a = np.einsum('iab,bi->ai', u_blocks, u)
                b = np.einsum('iab,bi->ai', v_blocks, v)
                if cross:
                    du, dv = _cross_action(scaled, self._cx, self._cy, u, v)
                    a += du
                    b += dv
                return np.concatenate((a.ravel(), b.ravel()))

            def operator(u: Array, v: Array, cross: bool) -> LinearOperator:
                action: Callable[[Array], Array] = lambda x: apply(x, u, v, cross)
                return LinearOperator((size, size), matvec=action, dtype=float)

            self._wall_system = (operator(ub, vb, True), operator(ui, vi, False))
        else:
            self._wall_system = None
        self._shift = key

    def _split_edges(self, edges: Array) -> tuple[Array, Array]:
        g = self.ops.grid
        split = 2*(g.nx-1)
        return edges[:split].reshape(2, g.nx-1), edges[split:].reshape(2, g.ny-1)

    def _correct_forces(self, fu: Array, fv: Array, viscosity: float) -> tuple[int, ...]:
        if self._wall_system is None:
            return (0,)*fu.shape[2]
        wall, preconditioner = self._wall_system
        sx, sy = self._sx, self._sy
        curl = (sy*fu[1:] - sx*fv[:, 1:])*self._weight[:, :, None]
        ru = np.einsum('ay,yic->aic', self._py[:, 1:], sy*curl)
        rv = np.einsum('ax,jxc->ajc', self._px[:, 1:], -sx*curl)
        iterations = []
        for col in range(fu.shape[2]):
            trace = np.concatenate((ru[:, :, col].ravel(), rv[:, :, col].ravel()))
            count = 0

            def callback(_: Array) -> None:
                nonlocal count
                count += 1

            z, info = cg(wall, trace, M=preconditioner, rtol=self.krylov_tolerance,
                         maxiter=self.max_iterations, callback=callback)
            if info != 0:
                raise RuntimeError(f'Wall Stokes CG failed with info={info}')
            zu, zv = self._split_edges(z)
            fu[:, :, col] -= viscosity*(self._py.T@zu)
            fv[:, :, col] -= viscosity*(zv.T@self._px)
            iterations.append(count)
        return tuple(iterations)

    def _solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult:
        if not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0 or mass+viscosity <= 0:
            raise ValueError('Require mass,viscosity >= 0 and nonzero total')
        g = self.ops.grid
        if (rhs.ndim not in (1, 2) or rhs.shape[0] != g.size
                or rhs.size == 0 or not np.isfinite(rhs).all()):
            raise ValueError('Invalid Stokes RHS')
        start = perf_counter()
        nx, ny = g.nx, g.ny
        force = np.asarray(rhs, dtype=float).reshape(g.size, -1)
        cols = force.shape[1]
        self._prepare_shift(mass, viscosity)
        fu = _transform(force[:g.nu].reshape(ny, nx-1, cols), self._u_basis, False, True)
        fv = _transform(force[g.nu:].reshape(ny-1, nx, cols), self._v_basis, False, True)
        iterations = self._correct_forces(fu, fv, viscosity)

        sx, sy = self._sx, self._sy
        curl = (sy*fu[1:] - sx*fv[:, 1:])*self._weight[:, :, None]
        pressure_modes = np.zeros((ny, nx, cols))
        pressure_modes[:, 1:] -= sx*fu
        pressure_modes[1:, :] -= sy*fv
        pressure_modes *= self._poisson[:, :, None]
        fu[0] = 0
        fu[1:] = sy*curl
        fv[:, 0] = 0
        fv[:, 1:] = -sx*curl
        u = _transform(fu, self._u_basis, True, True).reshape(g.nu, cols)
        v = _transform(fv, self._v_basis, True, True).reshape(g.nv, cols)
        velocity = np.concatenate((u, v))
        pressure = _transform(pressure_modes, self._pressure_basis, True, True)

        if viscosity:
            defect = self.ops.apply_K(velocity)
            defect *= viscosity
            if mass == 1:
                defect += velocity
            elif mass:
                defect += mass*velocity
        else:
            defect = mass*velocity
        defect -= self._divergence_transpose(pressure.reshape(g.np, cols))
        defect -= force
        residual = float(np.max(np.abs(defect))/(1+np.max(np.abs(force))))
        divergence = float(np.max(np.abs(self._divergence(velocity))))
        if (not np.isfinite(pressure).all() or not np.isfinite(velocity).all()
                or residual > self.tolerance
                or divergence > self.tolerance*(1+np.max(np.abs(velocity)))):
            raise RuntimeError(f'Stokes residual={residual:.3e}, divergence={divergence:.3e}')
        self.solve_seconds += perf_counter()-start
        self.total_iterations += sum(iterations)
        self.last_iterations = iterations
        self.solves += 1
        self.right_hand_sides += cols
        if rhs.ndim == 1:
            return StokesResult(velocity[:, 0], pressure[:, :, 0], residual, divergence)
        return StokesResult(velocity, pressure, residual, divergence)
