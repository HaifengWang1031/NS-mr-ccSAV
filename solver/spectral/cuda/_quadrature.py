"""Device Gauss sampling and Riesz projection in the CPU Legendre basis."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
from scipy.linalg import cho_solve_banded

from solver.spectral.basis import legendre_values
from solver.spectral.mass import TensorMass
from solver.spectral.solenoidal_lifting import SolenoidalLid

from ._folded import Axis, Values

if TYPE_CHECKING:
    from solver.spectral.assembly import Array, Space
    from solver.spectral.lifting import LidLifting

    from ._field_graphs import FieldGraphs

_FOLD_MIN_SIZE = 384
# The two-field flux graph stays faster than folded derivative sampling
# through 512 modes on the measured H100. Keep the existing large-grid path.
_SOLENOIDAL_FOLD_MIN_SIZE = 640


_SAMPLES = 'float64 u, float64 v, float64 ux, float64 uy, float64 vx, float64 vy'
_LID = 'float64 gu, float64 gx, float64 gy, float64 gv, float64 hx, float64 hy'
_FLUX = cp.ElementwiseKernel(
    'float64 u, float64 v, float64 gu, float64 gv', 'float64 uu, float64 uv, float64 vv',
    '''uu = u*(u+2.*gu); uv = u*(v+gv)+v*gu; vv = v*(v+2.*gv);''',
    'legendre_solenoidal_flux',
)
_FLUX_WORK = cp.ElementwiseKernel(
    'float64 uu, float64 uv, float64 vv, float64 gx, float64 gy, float64 hx, float64 w',
    'float64 out', 'out = w*((vv-uu)*gx - uv*(gy+hx));',
    'legendre_solenoidal_flux_work',
)
_STRONG_PRODUCTS = cp.ElementwiseKernel(
    _SAMPLES, 'float64 nx, float64 ny',
    '''const double half_div = .5 * (ux + vy);
       nx = u * ux + v * uy + u * half_div;
       ny = u * vx + v * vy + v * half_div;''',
    'legendre_strong_products',
)
_WEAK_PRODUCTS = cp.ElementwiseKernel(
    f'{_SAMPLES}, {_LID}',
    'float64 ax, float64 ay, float64 uu, float64 uv, float64 vv',
    '''const double a = u + gu, b = v + gv;
       ax = a * (ux + gx) + b * (uy + gy);
       ay = a * (vx + hx) + b * (vy + hy);
       uu = a * a; uv = a * b; vv = b * b;''',
    'legendre_weak_products',
)
_LID_WORK = cp.ReductionKernel(
    f'float64 u, float64 v, float64 ax, float64 ay, {_LID}, float64 w', 'float64 out',
    '''w * (ax*gu + ay*gv - ((u+gu)*gx + (v+gv)*gy)*(u+gu)
                         - ((u+gu)*hx + (v+gv)*hy)*(v+gv))''',
    'a + b', 'out = .5 * a', '0',
    'legendre_lid_work',
)
_MODAL_DIVERGENCE = cp.ElementwiseKernel(
    'raw float64 uv, int32 n, int32 m, float64 sx, float64 sy', 'float64 out', r'''
    const int x = i / m, y = i % m;
    double div = 0.;
    if (x>=1 && x<=n) {
        const int a = (x-1)*n;
        double v = y<n ? uv[a+y] : 0.;
        if (y>=2) v -= uv[a+y-2];
        div += sx*(2*x+1)*v;
    }
    if (y>=1 && y<=n) {
        const int b = n*n+y-1;
        double v = x<n ? uv[b+x*n] : 0.;
        if (x>=2) v -= uv[b+(x-2)*n];
        div += sy*(2*y+1)*v;
    }
    out = div;
    ''', 'legendre_modal_divergence',
)
_DIVERGENCE = cp.ReductionKernel(
    'float64 ux, float64 vy, float64 gx', 'float64 out',
    'fabs((ux + gx) + vy)', 'isnan(a) || a > b ? a : b', 'out = a', '0',
    'legendre_divergence_inf',
)
_KINETIC = cp.ReductionKernel(
    'float64 u, float64 v, float64 gu, float64 gv, float64 w', 'float64 out',
    'w * ((u + gu) * (u + gu) + (v + gv) * (v + gv))', 'a + b', 'out = .5 * a', '0',
    'legendre_kinetic',
)
_H1 = cp.ReductionKernel(
    'float64 ux, float64 uy, float64 vx, float64 vy, float64 gx, float64 gy, float64 hx, float64 hy, float64 w',
    'float64 out', 'w * ((ux+gx)*(ux+gx) + (uy+gy)*(uy+gy) + (vx+hx)*(vx+hx) + (vy+hy)*(vy+hy))',
    'a + b', 'out = a', '0', 'legendre_h1_seminorm_squared',
)
_MODIFIED_ENERGY = cp.ElementwiseKernel(
    'float64 kinetic, float64 r', 'float64 out',
    'const double shifted = r - 1.; out = kinetic + .5 * shifted * shifted;',
    'legendre_modified_energy',
)


class Quadrature:
    """A fixed FP64 tensor quadrature plan on the active CUDA device.

    Coefficients use [x, y], with a leading component axis when batched.
    Dense samples use [x, y]; folded sampling contracts y first and uses [y, x].
    """

    def __init__(self, space: Space, extra: int, lifting: LidLifting | SolenoidalLid | None,
                 *, solenoidal: bool = False) -> None:
        self._size = space.size
        x, wx, y, wy = space.nodes(extra=extra)
        vx, vy = space.velocity_values(x, y)
        dx, dy = space.velocity_derivatives(x, y)
        self._prepare_divergence(space, x, y)
        self._prepare_lid(lifting, x, y, wx, wy)

        # Absorb the exact 1D mass inverses into the fixed projection factors.
        # Only use the integration-by-parts reduction at exact Gauss order.
        exact = 2*x.size - 1 >= 3*(space.size + 1)
        fold_min = _SOLENOIDAL_FOLD_MIN_SIZE if solenoidal else _FOLD_MIN_SIZE
        folded = exact and lifting is None and space.size >= fold_min
        use_flux = solenoidal and exact and not folded
        pointwise = exact and lifting is None and not use_flux
        mass = TensorMass(space)
        scale = 1. if pointwise or use_flux else .5
        rx = cho_solve_banded((mass.x, True), vx * (scale * wx))
        ry = cho_solve_banded((mass.y, True), vy * wy)
        self._folded: tuple[Axis, Axis] | None = None
        self._dense: tuple[cp.ndarray, ...] | None = None
        if folded:
            self._folded = Axis(vx, dx, rx), Axis(vy, dy, ry)
        else:
            self._dense = tuple(cp.asarray(a) for a in (vx, vy, dx, dy, rx, ry))
        self._derivative_riesz: tuple[cp.ndarray, cp.ndarray] | None = None
        if not pointwise:
            self._derivative_riesz = (
                cp.asarray(cho_solve_banded((mass.x, True), dx * (scale * wx))),
                cp.asarray(cho_solve_banded((mass.y, True), dy * wy)),
            )
        self._self_advection: cp.ndarray | None = None
        self._graphs: FieldGraphs | None = None
        if use_flux:
            from ._field_graphs import FieldGraphs

            if self._lid is not None:
                # Keep the original skew projection for the nonzero wall trace.
                # The curl-space Riesz matrices have unit scale on both axes.
                u, ux, uy, v, dv_dx, dv_dy = self._lid
                adv = cp.stack((u*ux+v*uy, u*dv_dx+v*dv_dy))
                stress = cp.stack((u*u, u*v, v*v))
                self._self_advection = .5*self._skew_projection(adv, stress)
            self._graphs = FieldGraphs(2*self._size**2)

    def _prepare_divergence(self, space: Space, x: Array, y: Array) -> None:
        """Use dense or parity-folded Legendre tables for the physical divergence."""
        self._modal: tuple[cp.ndarray, cp.ndarray] | None = None
        self._modal_fold: tuple[Values, Values] | None = None
        self._modal_scale = -2/space.lx, -2/space.ly
        if space.size >= 64:
            lx = legendre_values(space.size+1, 2*x/space.lx-1)
            ly = legendre_values(space.size+1, 2*y/space.ly-1)
            if space.size >= _FOLD_MIN_SIZE:
                self._modal_fold = Values(lx), Values(ly)
            else:
                self._modal = cp.asarray(lx), cp.asarray(ly)

    def _prepare_lid(self, lifting: LidLifting | SolenoidalLid | None,
                     x: Array, y: Array, wx: Array, wy: Array) -> None:
        """Upload the boundary lift and its independent derivative samples once."""
        self._lid: tuple[cp.ndarray | float, ...] | None = None
        self._lid_divergence: cp.ndarray | float = 0.
        self._weight: cp.ndarray | None = None
        if lifting is not None:
            self._weight = cp.asarray(np.outer(wx, wy))
            gu, gx, gy, _ = lifting.samples(x, y)
            horizontal = tuple(cp.asarray(a.T, order='C') for a in (gu, gx, gy))
            if isinstance(lifting, SolenoidalLid):
                _, gv = lifting.velocity(x, y)
                _, _, hx, _ = lifting.derivatives(x, y)
                # The curl lift has hy = -gx, hence no divergence contribution.
                self._lid = (*horizontal, cp.asarray(gv.T, order='C'),
                             cp.asarray(hx.T, order='C'), -horizontal[1])
            else:
                self._lid = (*horizontal, 0., 0., 0.)
                self._lid_divergence = horizontal[1]

    def _sample(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        assert self._dense is not None
        x, y, dx, dy, _, _ = self._dense
        coefficients = velocity.reshape(2, self._size, self._size)
        left = x.T @ coefficients
        left_dx = dx.T @ coefficients
        return left @ y, left_dx @ y, left @ dy

    def _flux_divergence(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        """Two velocity samples and both Cartesian Riesz loads for the curl space."""
        assert self._dense is not None and self._derivative_riesz is not None and self._graphs is not None
        x, y, _, _, rx, ry = self._dense
        dx, dy = self._derivative_riesz
        mm = self._graphs.matmul
        cu, cv = velocity.reshape(2, self._size, self._size)
        u, v = mm(mm(x.T, cu), y), mm(mm(x.T, cv), y)
        lid = self._lid
        gu, gv = (0., 0.) if lid is None else (lid[0], lid[3])
        uu, uv, vv = _FLUX(u, v, gu, gv)
        # The lid is a curl, so its vertical derivative equals -gx.
        work = 0. if lid is None else cp.sum(_FLUX_WORK(uu, uv, vv, lid[1], lid[2], lid[4], self._weight))
        nx = mm(dx, mm(uu, ry.T)) + mm(rx, mm(uv, dy.T))
        ny = mm(dx, mm(uv, ry.T)) + mm(rx, mm(vv, dy.T))
        # Integrate the variable stress by parts. Its wall trace vanishes.
        variable = cp.stack((nx, ny)).ravel()
        fixed = self._self_advection
        return (-variable if fixed is None else fixed-variable), work

    def close(self) -> None:
        if self._graphs is not None:
            self._graphs.close()

    def nonlinear(self, velocity: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray | float]:
        """Riesz convection and, for a fixed lid, its contribution to skew work."""
        if self._graphs is not None:
            return self._graphs.flux(self._flux_divergence, velocity)
        if self._folded is not None:
            x, y = self._folded
            c = velocity.reshape(2, self._size, self._size)
            left, left_dy = y.sample(c)
            values, dx = x.sample(left.swapaxes(-1, -2))
            dy = x.value(left_dy.swapaxes(-1, -2))
            advection = cp.empty_like(values)
            _STRONG_PRODUCTS(values[0], values[1], dx[0], dy[0], dx[1], dy[1], advection[0], advection[1])
            projected = y.project(x.project(advection).swapaxes(-1, -2))
            return cp.ascontiguousarray(projected).reshape(-1), 0.
        assert self._dense is not None
        _, _, _, _, rx, ry = self._dense
        values, dx, dy = self._sample(velocity)
        samples = (values[0], values[1], dx[0], dy[0], dx[1], dy[1])
        advection = cp.empty_like(values)
        if self._derivative_riesz is None:
            _STRONG_PRODUCTS(*samples, advection[0], advection[1])
            return (rx @ (advection @ ry.T)).reshape(-1), 0.

        # Form the weak fluxes once: the xy product is shared by both derivatives.
        flux = cp.empty((3, *values.shape[1:]), dtype=cp.float64)
        lid = self._lid if self._lid is not None else (0.,)*6
        _WEAK_PRODUCTS(*samples, *lid, advection[0], advection[1], flux[0], flux[1], flux[2])
        work = 0. if self._lid is None else _LID_WORK(*samples[:2], advection[0], advection[1], *self._lid,
                                                    self._weight)
        return self._skew_projection(advection, flux), work

    def _skew_projection(self, advection: cp.ndarray, flux: cp.ndarray) -> cp.ndarray:
        assert self._dense is not None and self._derivative_riesz is not None
        _, _, _, _, rx, ry = self._dense
        rx_dx, ry_dy = self._derivative_riesz
        right = advection @ ry.T
        right -= flux[1:] @ ry_dy.T
        coefficients = rx @ right
        coefficients -= rx_dx @ (flux[:2] @ ry.T)
        return coefficients.reshape(-1)

    def divergence_inf(self, velocity: cp.ndarray, *, with_boundary_data: bool = True) -> cp.ndarray:
        """Maximum physical divergence on the Gauss grid, without sampling unused derivatives."""
        lift = with_boundary_data and self._lid is not None
        gx = self._lid_divergence if lift else 0.
        if self._modal is not None or self._modal_fold is not None:
            # phi_k' = -(2k+3) L_{k+1}; combine derivatives in modal space.
            width = self._size+2
            modal = _MODAL_DIVERGENCE(velocity, self._size, width, *self._modal_scale,
                                      size=width**2).reshape(width, width)
            if self._modal_fold is not None:
                x, y = self._modal_fold
                left = y.value(modal).T
                # With lid data reconstruct both signs before adding its derivative.
                return _DIVERGENCE(x.value(left).T, 0., gx) if lift else x.max_abs(left)
            assert self._modal is not None
            lx, ly = self._modal
            return _DIVERGENCE((lx.T @ modal) @ ly, 0., gx)
        assert self._dense is not None
        x, y, dx, dy, _, _ = self._dense
        u, v = velocity.reshape(2, self._size, self._size)
        ux = (dx.T @ u) @ y
        vy = (x.T @ v) @ dy
        return _DIVERGENCE(ux, vy, gx)

    def diagnostics(self, velocity: cp.ndarray, r: cp.ndarray
                    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Integrals of the total lifted velocity, including boundary cross terms."""
        assert self._weight is not None and self._lid is not None
        values, dx, dy = self._sample(velocity)
        gu, gx, gy, gv, hx, hy = self._lid
        kinetic = _KINETIC(values[0], values[1], gu, gv, self._weight)
        return (kinetic, _MODIFIED_ENERGY(kinetic, r), _DIVERGENCE(dx[0], dy[1], self._lid_divergence),
                _H1(dx[0], dy[0], dx[1], dy[1], gx, gy, hx, hy, self._weight))
