"""Assemble full MHD stage loads from histories stored only on the strict band."""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import cupy as cp

if TYPE_CHECKING:
    from solver.schemes.device_stage import WeightedTerm


@lru_cache(maxsize=32)
def _merge_kernel(ny: int, width: int, by: int, bx: int, n_full: int, n_band: int) -> cp.ElementwiseKernel:
    args = ', '.join(f'float64 a{j}, {"raw " if j >= n_full else ""}complex128 z{j}'
                     for j in range(n_full+n_band))
    full = ''.join(f'total += a{j}*z{j};' for j in range(n_full))
    band = ''.join(f'total += a{j}*z{j}[k];' for j in range(n_full,n_full+n_band))
    return cp.ElementwiseKernel(
        args, 'complex128 dst',
        f'''complex<double> total(0., 0.); {full}
            constexpr int width = {width}, plane = {ny*width}, bx = {bx}, half = {by//2};
            const int j = i % plane, y = j / width, x = j % width;
            if (x < bx && (y <= half || y >= {ny}-half)) {{
                const size_t k = (i/plane*{by}+(y <= half ? y : y+{by}-{ny}))*bx+x;
                {band}
            }}
            dst = total;''',
        'fourier_merge_stage_band', options=('--fmad=false',),
    )


def merge(out: cp.ndarray, full: tuple[WeightedTerm, ...], band: tuple[WeightedTerm, ...] | list[WeightedTerm]) -> None:
    """Accumulate in stage order, extending each packed operand with spectral zeros.

    Compact y rows are ordered as in a Fourier transform: 0..k, -k..-1.
    """
    ny, width = out.shape[-2:]
    by, bx = band[0][1].shape[-2:]
    args = tuple(x for pair in (*full, *band) for x in pair)
    _merge_kernel(ny, width, by, bx, len(full), len(band))(*args, out)
