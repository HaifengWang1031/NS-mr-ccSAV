"""Orthonormal real FFTW transforms on the two MAC spatial axes."""
from collections import OrderedDict
from math import sqrt
from threading import Lock
from typing import Literal

import numpy as np
import pyfftw

from .grid import Array

TensorTransform = Literal['dct2', 'dst1', 'dst2']
TensorAxes = tuple[TensorTransform, TensorTransform]
_DIRECTIONS = {
    'dct2': ('FFTW_REDFT10', 'FFTW_REDFT01'),
    'dst1': ('FFTW_RODFT00', 'FFTW_RODFT00'),
    'dst2': ('FFTW_RODFT10', 'FFTW_RODFT01'),
}
_ALIGNMENT = max(np.dtype(np.float64).alignment, pyfftw.simd_alignment)


def _scale_edges(values: Array, kinds: TensorAxes, factor: float) -> None:
    for axis, kind in enumerate(kinds):
        if kind != 'dst1':
            edge = 0 if kind == 'dct2' else -1
            if axis == 0:
                values[edge, ...] *= factor
            else:
                values[:, edge, ...] *= factor


class TensorTransforms:
    """Scope plan reuse and worker count to a MAC solver, not to the process."""

    def __init__(self, workers: int) -> None:
        self._workers = workers
        self._plans: OrderedDict[
            tuple[tuple[int, ...], tuple[int, ...], TensorAxes, bool], pyfftw.FFTW
        ] = OrderedDict()
        self._lock = Lock()

    def transform(self, values: Array, kinds: TensorAxes, *, inverse: bool, overwrite: bool) -> Array:
        # Out-of-place callers own the source; only fresh solver temporaries can be reused.
        out = values
        if not (overwrite and values.dtype == np.float64 and values.flags.c_contiguous and values.flags.writeable
                and pyfftw.is_byte_aligned(values, n=_ALIGNMENT)):
            out = pyfftw.empty_aligned(values.shape, dtype=np.float64, n=_ALIGNMENT)
            np.copyto(out, values)
        # Singleton axes can have different strides even in C-contiguous arrays.
        key = (out.shape, out.strides, kinds, inverse)
        # A bound plan is mutable; rebinding and execute form one operation.
        with self._lock:
            plan = self._plans.get(key)
            if plan is None:
                directions = tuple(_DIRECTIONS[kind][inverse] for kind in kinds)
                plan = pyfftw.FFTW(out, out, axes=(0, 1), direction=directions,
                                   flags=('FFTW_ESTIMATE',), threads=self._workers)
                if len(self._plans) == 12:
                    self._plans.popitem(last=False)
                self._plans[key] = plan
            else:
                self._plans.move_to_end(key)
                plan.update_arrays(out, out)
            # FFTW's type-III kernels give the exceptional mode half the ordinary
            # weight. Orthonormal DCT-II/DST-II instead give it 1/sqrt(2) weight.
            if inverse:
                _scale_edges(out, kinds, sqrt(2.))
            plan.execute()
        ny, nx = values.shape[:2]
        out *= .5 / sqrt((ny + (kinds[0] == 'dst1')) * (nx + (kinds[1] == 'dst1')))
        if not inverse:
            _scale_edges(out, kinds, sqrt(.5))
        return out
