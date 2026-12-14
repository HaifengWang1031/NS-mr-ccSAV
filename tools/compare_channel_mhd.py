"""Short CPU cross-check of pressure-driven Bandaru channel MHD.

Start at rest in the imposed harmonic field. Vary only space at fixed SDIRK3
steps within each Q. Compare both solenoidal fields at the final time in the
MAC face norm. Expect decreasing discrepancies and a smaller change under
spectral refinement. Neither discretization is an exact solution.
"""
from pathlib import Path
from typing import Any, NamedTuple

import h5py
import numpy as np
from scipy.special import roots_legendre

from run_support.records import begin_run, fail_run, finish_run
from run_support.source import PROJECT, provenance
from solver.channel import ChannelGrid
from solver.channel.mhd import ChannelMHD
from solver.fourier_legendre import ChannelSpace, ChannelState, FourierLegendreMHD
from solver.integrate import integrate
from solver.mac.grid import Array
from solver.schemes.sdirk3 import SDIRK3

MAC = (24, 48, 96)
SPECTRAL = ((12, 20), (18, 30))
Q_VALUES = (.3, .5)
PHYSICS = dict(beta=1., epsilon=.005, drive=1., wall_amplitude=1.)
DT, STEPS, FACE_ORDER = .005, 200, 18
ROOT = PROJECT/'runs/fourier_legendre/mac-v1'


class Faces(NamedTuple):
    """MAC [z,x] layout without the duplicate periodic endpoint."""
    u: Array
    w: Array
    bx: Array
    bz: Array


def _average(model: FourierLegendreMHD, state: ChannelState, grid: ChannelGrid) -> Faces:
    """Integrate normal components along each face, including both wall fluxes."""
    nodes, weights = roots_legendre(FACE_ORDER)
    x: Array = np.arange(grid.nx, dtype=float)*grid.hx
    z = np.linspace(-1., 1., grid.ny+1)
    xq = x[:, None]+.5*grid.hx*(1+nodes)
    zq = z[:-1, None]+.5*grid.hy*(1+nodes)
    vertical = model.evaluate(state, x, zq.ravel())
    horizontal = model.evaluate(state, xq.ravel(), z)

    def avg(a: Array) -> Array:
        return a.reshape(-1, grid.ny, FACE_ORDER) @ (.5*weights)

    return Faces(avg(vertical.u).T, avg(horizontal.w.T), avg(vertical.bx).T, avg(horizontal.bz.T))


def _difference(a: Faces, ref: Faces) -> dict[str, float]:
    """Use half dual-cell areas for both wall rows. Common cell area cancels."""
    def norm(x: Array, z: Array) -> float:
        square = np.sum(x*x)+np.sum(z[1:-1]**2)+.5*np.sum(z[[0, -1]]**2)
        return float(np.sqrt(square))

    return dict(velocity=norm(a.u-ref.u, a.w-ref.w)/norm(ref.u, ref.w),
                magnetic=norm(a.bx-ref.bx, a.bz-ref.bz)/norm(ref.bx, ref.bz))


def _advance(model: Any, out: h5py.Group) -> Any:
    result = integrate(model, SDIRK3(), model.initial(), np.full(STEPS, DT))
    out.attrs.update(status=result.status, seconds=result.seconds, error=result.error)
    if not result.diagnostics:
        raise RuntimeError(f'{out.name} lacks initial diagnostics. {result.error}')
    out['times'] = result.times
    for key in result.diagnostics[0]:
        out[key] = [row[key] for row in result.diagnostics]
    out['stage_residual'] = [[s['residual'] for s in group] for group in result.stages]
    if (result.status != 'complete' or len(result.stages) != STEPS
            or not np.isclose(result.final.t, DT*STEPS, rtol=1e-12, atol=0.)):
        raise RuntimeError(f'{out.name} at {result.final.t}: {result.error or "incomplete"}')
    return result.final


def _compare(q: float, group: h5py.Group) -> list[dict[str, Any]]:
    solutions = []
    for k, n in SPECTRAL:
        model = FourierLegendreMHD(ChannelSpace(k, n), Q=q, **PHYSICS)
        out = group.create_group(f'spectral-{k}-{n}')
        state = _advance(model, out)
        out['coefficients'] = model.vector(state)
        solutions.append((model, state))

    rows = []
    for n in MAC:
        grid = ChannelGrid(n, n, lx=2*np.pi, ly=2.)
        mac = ChannelMHD(grid, kappa=1., Q=q, workers=None, **PHYSICS)
        out = group.create_group(f'mac-{n}')
        last = _advance(mac, out)
        bx, bz = mac.magnetic_field(last.alpha)
        faces = Faces(last.u[:, :-1], last.v, bx[:, :-1], bz)
        coarse, fine = [_average(m, s, grid) for m, s in solutions]
        expected = np.diff(np.sin(np.linspace(0., 2*np.pi, n+1)))/grid.hx
        for name, values in (('mac', faces), ('spectral_coarse', coarse), ('spectral_fine', fine)):
            for key, field in values._asdict().items():
                out[f'faces/{name}/{key}'] = field
            if np.max(abs(values.bz[[0, -1]]-expected)) > 1.e-12:
                raise RuntimeError(f'{out.name} {name} wall flux mismatch')
        row = dict(n=n, mac_relative=_difference(faces, fine),
                   spectral_relative=_difference(coarse, fine))
        print(q, row, flush=True)
        rows.append(row)
    return rows


def run(root: Path = ROOT) -> Path:
    """Save physical diagnostics and matched native faces in a new run directory."""
    config = dict(scheme='sdirk3', dt=DT, steps=STEPS, kappa=1., **PHYSICS,
                  Q=list(Q_VALUES), mac_sizes=list(MAC), spectral=[list(s) for s in SPECTRAL],
                  initial='rest plus harmonic wall field', face_order=FACE_ORDER,
                  reference='finest spectrum averaged onto individual MAC faces',
                  norm='relative L2, half weight at walls, no repeated periodic endpoint')
    source = provenance(task_paths=('tools/__init__.py', 'tools/compare_channel_mhd.py'))
    directory, manifest = begin_run(root, config, source, metadata={'representation': 'channel-mac-fl-v1'})
    try:
        temporary = directory/'results.tmp'
        with h5py.File(temporary, 'x') as data:
            metrics = {str(q): _compare(q, data.create_group(f'Q-{q}')) for q in Q_VALUES}
        temporary.replace(directory/'results.h5')
        finish_run(directory, manifest, status='complete', error='', metrics=metrics)
    except Exception as exc:
        fail_run(directory, manifest, exc)
        raise
    return directory


if __name__ == '__main__':
    print(run())
