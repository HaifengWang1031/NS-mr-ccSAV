"""Matrix-free MAC checks for the reconstructed SDIRK3 SAV stage."""
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from .grid import Array, MACGrid


@njit(cache=True, parallel=True)
def _check(u: Array, p: Array, rhs: Array, conv: Array, hx: float, hy: float,
           shift: float, dt: float, response: float) -> tuple[Array, float, float, float]:
    ny, nx = p.shape
    nu = ny*(nx-1)
    ax, ay = 1/hx**2, 1/hy**2
    linear = np.empty_like(u)
    defect = forcing = adv = divergence = vmax = 0.
    for j in prange(ny):  # type: ignore[attr-defined]  # Numba's prange stub lacks iteration.
        dm = fm = am = divm = um = 0.
        for comp in range(2):
            width, height, offset = nx-1+comp, ny-comp, comp*nu
            if j >= height:
                continue
            for i in range(width):
                k = offset+j*width+i
                value = u[k]
                lap = ((2+(comp==1 and (i==0 or i==width-1)))*ax +
                       (2+(comp==0 and (j==0 or j==height-1)))*ay)*value
                if i:
                    lap -= ax*u[k-1]
                if i+1 < width:
                    lap -= ax*u[k+1]
                if j:
                    lap -= ay*u[k-width]
                if j+1 < height:
                    lap -= ay*u[k+width]
                linear[k] = lap
                grad = (p[j,i+1]-p[j,i])/hx if comp==0 else (p[j+1,i]-p[j,i])/hy
                r = ((value+shift*lap)+dt*grad)-rhs[k]+response*conv[k]
                dm = max(dm, abs(r) if np.isfinite(r) else np.inf)
                fm = max(fm, abs(rhs[k]))
                am = max(am, abs(conv[k]))
                um = max(um, abs(value))
        for i in range(nx):
            east = u[j*(nx-1)+i] if i<nx-1 else 0.
            west = u[j*(nx-1)+i-1] if i else 0.
            north = u[nu+j*nx+i] if j<ny-1 else 0.
            south = u[nu+(j-1)*nx+i] if j else 0.
            div = (east-west)/hx+(north-south)/hy
            divm = max(divm, abs(div) if np.isfinite(div) else np.inf)
        defect = max(defect, dm)
        forcing = max(forcing, fm)
        adv = max(adv, am)
        divergence = max(divergence, divm)
        vmax = max(vmax, um)
    denominator = 1+forcing+abs(response)*adv
    return linear, defect/denominator if np.isfinite(defect) else np.inf, divergence, vmax


def check_stage(grid: MACGrid, velocity: Array, pressure: Array, rhs: Array,
                convection: Array, *, shift: float, dt: float,
                response: float) -> tuple[Array, float, float, float]:
    """Use up to four check threads without changing the caller's thread mask."""
    prior = get_num_threads()
    workers = min(4, prior)
    if workers != prior:
        set_num_threads(workers)
    try:
        return _check(velocity, pressure, rhs, convection, grid.hx, grid.hy, shift, dt, response)
    finally:
        if workers != prior:
            set_num_threads(prior)
