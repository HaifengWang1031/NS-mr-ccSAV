"""No-slip MAC Stokes solve by free-slip diagonalization and wall-space CG."""
from collections.abc import Callable
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from ._wall_kernels import full_residuals, recover_modes, recover_modes_parallel, wall_traces
from ._wall_parity import parity_cross_action
from ._wall_preconditioner import _cross_action, _curl_edges, _pressure_edges, _wall_matrix
from .grid import Array, MACGrid
from .stokes import StokesResult
from .tensor_stokes import TensorStokes, _tensor_basis


class WallReducedStokes(TensorStokes):
    """Solve the original no-slip equations using only tangential traces in CG.

    The most recent exact (mass, viscosity) wall system is reused. FFT workers
    apply to transforms outside CG; no full-grid transform is needed in CG.
    """

    def __init__(self, grid: MACGrid, *, tolerance: float = 1e-9,
                 parity: bool = False,
                 parallel_recovery: bool = False,
                 krylov_tolerance: float = 1e-12, max_iterations: int = 100,
                 fft_workers: int = 1) -> None:
        start = perf_counter()
        super().__init__(grid, tolerance=tolerance, krylov_tolerance=krylov_tolerance,
                         max_iterations=max_iterations, fft_workers=fft_workers)
        self._recover_modes = recover_modes_parallel if parallel_recovery else recover_modes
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
        self._parity = parity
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
            cross_apply = (parity_cross_action(scaled, self._cx, self._cy) if self._parity
                           else lambda u, v: _cross_action(scaled, self._cx, self._cy, u, v))

            def apply(x: Array, u_blocks: Array, v_blocks: Array, cross: bool) -> Array:
                u, v = self._split_edges(x)
                a = np.einsum('iab,bi->ai', u_blocks, u)
                b = np.einsum('iab,bi->ai', v_blocks, v)
                if cross:
                    du, dv = cross_apply(u, v)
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
        ru, rv = wall_traces(fu, fv, self._sx, self._sy, self._weight, self._px, self._py)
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

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult:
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
        transform = self._transforms.transform
        fu = transform(force[:g.nu].reshape(ny, nx-1, cols), self._u_basis.axes, inverse=False, overwrite=False)
        fv = transform(force[g.nu:].reshape(ny-1, nx, cols), self._v_basis.axes, inverse=False, overwrite=False)
        iterations = self._correct_forces(fu, fv, viscosity)

        pressure_modes = self._recover_modes(fu, fv, self._sx, self._sy, self._weight, self._poisson)
        u = transform(fu, self._u_basis.axes, inverse=True, overwrite=True).reshape(g.nu, cols)
        v = transform(fv, self._v_basis.axes, inverse=True, overwrite=True).reshape(g.nv, cols)
        velocity = np.concatenate((u, v))
        pressure = transform(pressure_modes, self._pressure_basis.axes, inverse=True, overwrite=True)

        residual, divergence, vmax, finite = full_residuals(
            velocity, pressure, force, g.hx, g.hy, mass, viscosity,
        )
        if not finite or residual > self.tolerance or divergence > self.tolerance*(1+vmax):
            raise RuntimeError(f'Stokes residual={residual:.3e}, divergence={divergence:.3e}')
        self.solve_seconds += perf_counter()-start
        self.total_iterations += sum(iterations)
        self.last_iterations = iterations
        self.solves += 1
        self.right_hand_sides += cols
        if rhs.ndim == 1:
            return StokesResult(velocity[:, 0], pressure[:, :, 0], residual, divergence)
        return StokesResult(velocity, pressure, residual, divergence)
