"""FFT acceleration of the SAME periodic MAC saddle system, not spectral derivatives."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from pyfftw.interfaces.scipy_fft import irfft, rfft
from scipy import fft as scipy_fft
from scipy.linalg.lapack import zgbtrf, zgbtrs

from ..mac.grid import Array
from ..mac.operators import _laplacian_1d
from ..mac.stokes import StokesResult
from .operators import ChannelOperators


@dataclass
class _Band:
    lu: np.ndarray
    pivots: np.ndarray
    bandwidth: int

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        result, info = zgbtrs(self.lu, self.bandwidth, self.bandwidth,
                             np.asfortranarray(rhs, dtype=complex), self.pivots, overwrite_b=True)
        if info != 0:
            raise RuntimeError(f'Channel band solve info={info}')
        return result


def _lapack_band(matrix: sp.spmatrix, bandwidth: int) -> np.ndarray:
    coo = matrix.tocoo()
    if np.max(np.abs(coo.row-coo.col), initial=0) > bandwidth:
        raise RuntimeError('Channel matrix exceeds declared bandwidth')
    # LAPACK reserves bandwidth extra rows above the original upper band for LU fill.
    ab = np.zeros((3*bandwidth+1, matrix.shape[0]), dtype=complex, order='F')
    ab[2*bandwidth+coo.row-coo.col, coo.col] = coo.data
    return ab


def _factor(ab: np.ndarray, bandwidth: int) -> _Band:
    lu, pivots, info = zgbtrf(ab, bandwidth, bandwidth, overwrite_ab=True)
    if info != 0:
        raise RuntimeError(f'Channel band factorization info={info}')
    return _Band(lu, pivots, bandwidth)


class FFTStokes:
    """One banded velocity-pressure solve per x mode, with bounded shift-factor reuse.

    The staggered x divergence symbol is (exp(i*theta)-1)/hx; gradient is its
    negative conjugate and the Laplacian eigenvalue is 4*sin(theta/2)^2/hx².
    Nonzero modes retain all pressure rows. Only the zero-mode pressure mean is gauged.
    """
    def __init__(self, operators: ChannelOperators, cache_size: int = 4,
                 tolerance: float = 1e-10, *, workers: int | None = None) -> None:
        if type(cache_size) is not int or cache_size < 1 or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Invalid channel FFT solver controls')
        if workers is not None and (type(workers) is not int or workers < 1):
            raise ValueError('Channel workers must be a positive integer')
        self.ops, self.cache_size, self.tolerance = operators, cache_size, tolerance
        self.cache: OrderedDict[tuple[float, float], tuple[_Band, list[_Band]]] = OrderedDict()
        self.factorizations = 0
        self.factorization_seconds = 0.
        self.solve_seconds = 0.
        grid = operators.grid
        self._workers = 1 if workers is None else workers
        self._rfft, self._irfft = (rfft, irfft) if workers is None else (scipy_fft.rfft, scipy_fft.irfft)
        modes = grid.nx//2
        blocks = min(self._workers, modes)
        self._mode_blocks = tuple(range(i*modes//blocks, (i+1)*modes//blocks) for i in range(blocks))
        self._pool = ThreadPoolExecutor(max_workers=blocks) if blocks > 1 else None
        ny = grid.ny
        ku = _laplacian_1d(ny, grid.hy, True)
        kv = _laplacian_1d(ny-1, grid.hy, False)
        dy = sp.diags([np.ones(ny-1), -np.ones(ny-1)], [0, -1],
                      shape=(ny, ny-1), format='csr')/grid.hy
        order = []
        for j in range(ny):
            order.extend([j, 2*ny-1+j])
            if j < ny-1:
                order.append(ny+j)
        ordering = np.array(order)
        self._velocity_positions = np.argsort(ordering)[:2*ny-1]
        self._zero_diffusion = _lapack_band(ku, 1)
        pressure_zero = sp.csr_matrix((ny, ny))
        diffusion = sp.block_diag((ku, kv, pressure_zero), format='csr')
        # Negated continuity makes the off-diagonal blocks adjoints.
        constraints = sp.bmat([[pressure_zero, None, pressure_zero],
                               [None, sp.csr_matrix(kv.shape), -dy.T],
                               [pressure_zero, -dy, pressure_zero]], format='csr')
        self._diffusion = _lapack_band(diffusion[ordering, :][:, ordering], 3)
        self._constraints = _lapack_band(constraints[ordering, :][:, ordering], 3)
        theta = 2*np.pi*np.arange(1, grid.nx//2+1)/grid.nx
        self._dx = (np.exp(1j*theta)-1)/grid.hx
        if grid.nx % 2 == 0:
            self._dx[-1] = -2/grid.hx
        self._kx = 4*np.sin(theta/2)**2/grid.hx**2

    def _factors(self, mass: float, viscosity: float) -> tuple[_Band, list[_Band]]:
        key = (float(mass), float(viscosity))
        if key not in self.cache:
            start = perf_counter()
            zero_band = viscosity*self._zero_diffusion
            zero_band[2] += mass
            zero = _factor(zero_band, 1)
            common = viscosity*self._diffusion
            common += self._constraints
            common[6, self._velocity_positions] += mass

            def factor_block(indices: range) -> list[_Band]:
                modes = []
                for k in indices:
                    band = common.copy(order='F')
                    band[6, self._velocity_positions] += viscosity*self._kx[k]
                    # In the y ordering each u is followed by its pressure.
                    d = self._dx[k]
                    band[5, 1::3] = -np.conj(d)
                    band[7, ::3] = -d
                    modes.append(_factor(band, 3))
                return modes

            modes = (factor_block(self._mode_blocks[0]) if self._pool is None else
                     list(chain.from_iterable(self._pool.map(factor_block, self._mode_blocks))))
            self.cache[key] = zero, modes
            self.factorizations += 1
            self.factorization_seconds += perf_counter()-start
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def _solve(self, rhs: Array, mass: float, viscosity: float) -> tuple[Array, Array, Array, Array]:
        grid = self.ops.grid
        if not np.isfinite([mass, viscosity]).all() or min(mass, viscosity) < 0 or mass+viscosity <= 0:
            raise ValueError('Require nonnegative mass/viscosity with nonzero total')
        if rhs.ndim not in (1, 2) or rhs.shape[0] != grid.size \
                or np.iscomplexobj(rhs) or not np.isfinite(rhs).all():
            raise ValueError('Invalid channel FFT RHS')
        zero, factors = self._factors(mass, viscosity)
        start = perf_counter()
        force = rhs if rhs.ndim == 2 else rhs[:, None]
        columns = force.shape[1]
        fu = self._rfft(force[:grid.nu].reshape(grid.ny, grid.nx, columns), axis=1,
                        norm='ortho', workers=self._workers)
        fv = self._rfft(force[grid.nu:].reshape(grid.ny-1, grid.nx, columns), axis=1,
                        norm='ortho', workers=self._workers)
        ny = grid.ny
        velocity_hat = np.empty((2*ny-1, grid.nx//2+1, columns), dtype=complex)
        velocity_hat[ny:, 0] = 0.
        pressure_hat = np.zeros((grid.ny, grid.nx//2+1, columns), dtype=complex)
        velocity_hat[:grid.ny, 0] = zero.solve(fu[:, 0])
        # Dy v=0 and v at both walls=0 imply v_0=0 and G_y p_0=fv_0.
        pressure_hat[1:, 0] = grid.hy*np.cumsum(fv[:, 0], axis=0)
        pressure_hat[:, 0] -= pressure_hat[:, 0].mean(axis=0)

        def solve_block(indices: range) -> None:
            # Each worker owns its LAPACK RHS and disjoint output modes.
            packed = np.empty((3*ny-1, columns), dtype=complex, order='F')
            for k in indices:
                m = k+1
                packed[::3] = fu[:, m]
                packed[1::3] = 0.
                packed[2::3] = fv[:, m]
                solved = factors[k].solve(packed)
                velocity_hat[:ny, m] = solved[::3]
                velocity_hat[ny:, m] = solved[2::3]
                pressure_hat[:, m] = solved[1::3]

        if self._pool is None:
            solve_block(self._mode_blocks[0])
        else:
            for _ in self._pool.map(solve_block, self._mode_blocks):
                pass
        velocity = self._irfft(velocity_hat, n=grid.nx, axis=1, norm='ortho',
                               workers=self._workers).reshape(grid.size, columns)
        pressure = self._irfft(pressure_hat, n=grid.nx, axis=1, norm='ortho', workers=self._workers)
        pressure -= pressure.mean(axis=(0, 1), keepdims=True)
        self.solve_seconds += perf_counter()-start
        defect = mass*velocity+viscosity*(self.ops.K@velocity) \
            +self.ops.G@pressure.reshape(grid.np, columns)-force
        residual = np.max(np.abs(defect), axis=0)/(1+np.max(np.abs(force), axis=0))
        divergence = np.max(np.abs(self.ops.D@velocity), axis=0)
        if not np.isfinite(velocity).all() or not np.isfinite(pressure).all() \
                or np.any(residual > self.tolerance) \
                or np.any(divergence > self.tolerance*(1+np.max(np.abs(velocity), axis=0))):
            raise RuntimeError(f'Channel FFT residual={residual.max():.3e}, divergence={divergence.max():.3e}')
        return velocity, pressure, residual, divergence

    def solve(self, rhs: Array, *, mass: float, viscosity: float) -> StokesResult:
        velocity, pressure, residual, divergence = self._solve(rhs, mass, viscosity)
        if rhs.ndim == 1:
            return StokesResult(velocity[:, 0], pressure[:, :, 0], float(residual[0]), float(divergence[0]))
        return StokesResult(velocity, pressure, float(residual.max()), float(divergence.max()))

    def solve_columns(self, loads: Array, *, mass: float, viscosity: float) -> list[StokesResult]:
        """Share FFTs and band substitutions while checking each RHS independently."""
        velocity, pressure, residual, divergence = self._solve(loads, mass, viscosity)
        return [StokesResult(velocity[:, k], pressure[:, :, k], float(residual[k]), float(divergence[k]))
                for k in range(velocity.shape[1])]
