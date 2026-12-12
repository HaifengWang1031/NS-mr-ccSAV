"""Fused full-grid passes for the wall-reduced MAC Stokes solver."""
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from .grid import Array
from .stokes import ColumnNorms


@njit(cache=True)
def wall_traces(fu: Array, fv: Array, sx: Array, sy: Array, weight: Array,
                px: Array, py: Array) -> tuple[Array, Array]:
    ny, nx = weight.shape
    cols = fu.shape[2]
    u = np.zeros((2, nx, cols))
    v = np.zeros((2, ny, cols))
    for j in range(ny):
        y = sy[j, 0, 0]
        for i in range(nx):
            x = sx[0, i, 0]
            for c in range(cols):
                curl = (y*fu[j+1, i, c] - x*fv[j, i+1, c])*weight[j, i]
                uc, vc = y*curl, -x*curl
                for side in range(2):
                    u[side, i, c] += py[side, j+1]*uc
                    v[side, j, c] += px[side, i+1]*vc
    return u, v


def _recover_modes(fu: Array, fv: Array, sx: Array, sy: Array, weight: Array,
                  poisson: Array) -> Array:
    """Recover pressure modes and overwrite the owned force buffers with velocity modes."""
    ny, nx = poisson.shape
    cols = fu.shape[2]
    pressure = np.empty((ny, nx, cols))
    # Row j owns fu[j], fv[j-1], and pressure[j].
    for j in prange(ny):  # type: ignore[attr-defined]
        y = sy[j-1, 0, 0] if j else 0.
        for i in range(nx):
            x = sx[0, i-1, 0] if i else 0.
            for c in range(cols):
                u = fu[j, i-1, c] if i else 0.
                v = fv[j-1, i, c] if j else 0.
                pressure[j, i, c] = (-x*u-y*v)*poisson[j, i]
                if i and j:
                    curl = (y*u-x*v)*weight[j-1, i-1]
                    fu[j, i-1, c] = y*curl
                    fv[j-1, i, c] = -x*curl
                else:
                    if i:
                        fu[j, i-1, c] = 0.
                    if j:
                        fv[j-1, i, c] = 0.
    return pressure


recover_modes = njit(cache=True)(_recover_modes)
_recover_parallel = njit(parallel=True)(_recover_modes)


def recover_modes_parallel(fu: Array, fv: Array, sx: Array, sy: Array,
                           weight: Array, poisson: Array) -> Array:
    prior = get_num_threads()
    if prior == 1:
        return recover_modes(fu, fv, sx, sy, weight, poisson)
    if prior > 4:
        set_num_threads(4)
    try:
        return _recover_parallel(fu, fv, sx, sy, weight, poisson)
    finally:
        if prior > 4:
            set_num_threads(prior)


def _full_residuals(u: Array, p: Array, f: Array, hx: float, hy: float,
                   mass: float, viscosity: float) -> tuple[Array, Array, Array, float, bool]:
    """Check every packed velocity face and pressure cell for all RHS columns."""
    ny, nx, cols = p.shape
    nu = ny*(nx-1)
    ax, ay = 1/hx**2, 1/hy**2
    # Each parallel iteration owns one row. Reduce over rows after both components.
    defect = np.zeros((ny, cols))
    force = np.zeros((ny, cols))
    divergence = np.empty((ny, cols))
    vmax = 0.
    bad = 0
    for component in range(2):
        width, height, offset = nx-1+component, ny-component, component*nu
        for j in prange(height):  # type: ignore[attr-defined]
            row_vmax = 0.
            row_bad = 0
            for c in range(cols):
                row_defect, row_force = defect[j, c], force[j, c]
                for i in range(width):
                    k = offset+j*width+i
                    wall_x = component == 1 and (i == 0 or i == width-1)
                    wall_y = component == 0 and (j == 0 or j == height-1)
                    diagonal = (2+wall_x)*ax+(2+wall_y)*ay
                    value = u[k, c]
                    r = mass*value
                    if viscosity:
                        lap = diagonal*value
                        if i:
                            lap -= ax*u[k-1, c]
                        if i+1 < width:
                            lap -= ax*u[k+1, c]
                        if j:
                            lap -= ay*u[k-width, c]
                        if j+1 < height:
                            lap -= ay*u[k+width, c]
                        r += viscosity*lap
                    if component == 0:
                        r += (p[j, i+1, c]-p[j, i, c])/hx
                    else:
                        r += (p[j+1, i, c]-p[j, i, c])/hy
                    r -= f[k, c]
                    row_bad += int(not (np.isfinite(value) and np.isfinite(r)))
                    row_defect = max(row_defect, abs(r))
                    row_force = max(row_force, abs(f[k, c]))
                    row_vmax = max(row_vmax, abs(value))
                defect[j, c], force[j, c] = row_defect, row_force
            vmax = max(vmax, row_vmax)
            bad += row_bad
    for j in prange(ny):  # type: ignore[attr-defined]
        row_bad = 0
        for c in range(cols):
            row_divergence = 0.
            for i in range(nx):
                east = u[j*(nx-1)+i, c] if i < nx-1 else 0.
                west = u[j*(nx-1)+i-1, c] if i else 0.
                north = u[nu+j*nx+i, c] if j < ny-1 else 0.
                south = u[nu+(j-1)*nx+i, c] if j else 0.
                div = (east-west)/hx+(north-south)/hy
                row_bad += int(not (np.isfinite(p[j, i, c]) and np.isfinite(div)))
                row_divergence = max(row_divergence, abs(div))
            divergence[j, c] = row_divergence
        bad += row_bad
    return defect, force, divergence, vmax, bad == 0


_residual_serial = njit(cache=True)(_full_residuals)
_residual_parallel = njit(parallel=True)(_full_residuals)


def full_residuals(u: Array, p: Array, f: Array, hx: float, hy: float,
                   mass: float, viscosity: float) -> tuple[ColumnNorms, float, bool]:
    """Check all RHS columns using up to four Numba workers."""
    prior = get_num_threads()
    evaluate = _residual_serial if prior == 1 else _residual_parallel
    if prior > 4:
        set_num_threads(4)
    try:
        defect, force, divergence, vmax, finite = evaluate(u, p, f, hx, hy, mass, viscosity)
    finally:
        if prior > 4:
            set_num_threads(prior)
    norms = ColumnNorms(defect.max(axis=0), force.max(axis=0), divergence.max(axis=0))
    return norms, vmax, finite
