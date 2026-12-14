"""Keep solver-independent field polynomials and diagnostics at requested nodes.

The first velocity row contains the mean axial velocity. Other velocity
rows are the stream function for (psi_Z,-psi_X). All magnetic rows are A.
Canonical polynomials make stored data portable across SVD implementations.
"""
from __future__ import annotations

from typing import Any

import h5py
import numpy as np

from solver.fourier_legendre import TearingModel
from solver.fourier_legendre.modes import apply_rows
from solver.fourier_legendre.space import Array


KEY_TIMES = (0, 1, 10, 50, 100, 140, 146, 153, 160, 170, 175, 177, 179, 180, 181, 182, 183,
             190, 200, 202, 205, 210, 220, 250, 300, 350, 400)


def canonical(cpu: TearingModel, q: Array) -> tuple[Array, Array]:
    """Transform both fields to ordinary Legendre polynomials without truncation."""
    pair = q.reshape(cpu.space.shape)
    stream, flux = apply_rows(pair, cpu.modes.potential)
    stream[0] = pair[0, 0]@cpu.modes.axial[0, 0]
    return stream, flux


def tail_energy(q: Array, stream: Array, flux: Array, kappa: float) -> tuple[float, float]:
    """Fractions above 7/8 of retained frequency or ordinary polynomial degree."""
    kmax = (len(flux)-1)//2
    start = 7*kmax//8+1
    total = float((q*q).sum())
    high_k = (q[:, start:kmax+1]**2).sum()+(q[:, kmax+start:]**2).sum()
    cut = 7*q.shape[-1]//8+1
    # Legendre derivative coefficients are parity-wise reverse cumulative sums.
    # Restrict to the tail before differentiating; lower entries cannot affect it.
    degrees = np.arange(cut, stream.shape[1])
    scale = 2*degrees+1
    wave = np.r_[0, np.arange(1, kmax+1), np.arange(1, kmax+1)]*kappa
    high_n = 0.
    for coeff in (stream, flux):
        kept = coeff[:, cut:]
        du = np.zeros_like(kept)
        for j in (0, 1):
            du[:, j:-1:2] = np.cumsum(kept[:, j+1::2][:, ::-1], axis=1)[:, ::-1]*scale[j:-1:2]
        if coeff is stream:
            du[0] = kept[0]
        high_n += float(((du**2+(wave[:, None]*kept)**2)*(2/scale)).sum())
    return float(high_k/total), high_n/total


def archive_frames(f: h5py.File, cpu: TearingModel, model: Any, run: Any, mode: str,
                   previous_o: float | None) -> float | None:
    """Compute all saved-node observables, retaining full fields according to the archive policy."""
    from postprocess.tearing import measure
    indices = [i for i, t in enumerate(run.snapshot_requests) if mode == 'full' or t in KEY_TIMES]
    f['field_indices'] = np.asarray(indices, dtype=np.int32)
    keep = {key: i for i, key in enumerate(indices)}
    shape = (len(indices), 2*cpu.space.kmax+1, cpu.space.n+4)
    stream = f.create_dataset('stream', shape, dtype='f8')
    flux = f.create_dataset('flux', shape, dtype='f8')
    records = []
    for i, snapshot in enumerate(run.snapshots):
        vector = model.vector(snapshot)
        q = vector if isinstance(vector, np.ndarray) else vector.get()
        psi, a = canonical(cpu, q)
        if i in keep:
            stream[keep[i]], flux[keep[i]] = psi, a
        # Start a new candidate near the unperturbed X. A missing frame ends
        # the current track, even if a later candidate passes the same filter.
        anchor = np.pi/cpu.parameters.k if previous_o is None else previous_o
        metrics = measure(a, previous_o=anchor)
        o = metrics['secondary_o']
        previous_o = float(o) if np.isfinite(o) else None
        metrics['tail_k'], metrics['tail_n'] = tail_energy(q.reshape(cpu.space.shape), psi, a,
                                                           cpu.space.kappa)
        records.append(metrics)
    if records:
        for key in records[0]:
            f['measure/'+key] = np.asarray([record[key] for record in records])
    return previous_o
