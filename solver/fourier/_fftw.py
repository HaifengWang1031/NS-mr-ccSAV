"""FFTW plans scoped to one Fourier space."""
from collections import OrderedDict
from threading import Lock
from typing import Any

import numpy as np
import pyfftw

_MAX_PLANS = 8


class FFTWTransforms:
    """Own aligned work arrays and serialize rebinding of each cached plan."""

    def __init__(self, shape: tuple[int, int], workers: int) -> None:
        self._shape = shape
        self._workers = workers
        self._plans: OrderedDict[tuple[bool, tuple[int, ...], np.dtype[Any]],
                                 tuple[pyfftw.FFTW, np.ndarray]] = OrderedDict()
        self._lock = Lock()

    def transform(self, array: np.ndarray, *, inverse: bool, overwrite: bool = False,
                  normalize_forward: bool = True) -> np.ndarray:
        """Forward-normalized by default; overwrite requires disposable input."""
        real = (array.real if inverse else array).dtype
        dtype = np.dtype(np.float32 if real.kind == 'f' and real.itemsize <= 4 else
                         np.longdouble if real.kind == 'f' and real.itemsize > 8 else np.float64)
        spectral = np.result_type(dtype, np.complex64)
        key = inverse, array.shape, dtype
        ny, nx = self._shape
        out = pyfftw.empty_aligned(
            (*array.shape[:-2], ny, nx if inverse else nx//2+1),
            dtype=dtype if inverse else spectral,
        )
        if out.size == 0:
            return out
        with self._lock:
            cached = self._plans.get(key)
            if cached is None:
                work = pyfftw.empty_aligned(array.shape, dtype=spectral if inverse else dtype)
                plan = pyfftw.FFTW(work, out, axes=(-2, -1),
                                       direction='FFTW_BACKWARD' if inverse else 'FFTW_FORWARD',
                                       flags=('FFTW_ESTIMATE',), threads=self._workers)
                if len(self._plans) == _MAX_PLANS:
                    self._plans.popitem(last=False)
                self._plans[key] = plan, work
            else:
                plan, work = cached
                self._plans.move_to_end(key)
            # Multidimensional c2r destroys input. Borrow it only when ownership
            # was transferred and its strides and alignment match the plan.
            if ((not inverse or overwrite) and array.flags.c_contiguous and array.flags.writeable
                    and array.strides == work.strides and array.dtype == work.dtype
                    and array.ctypes.data % plan.input_alignment == 0):
                source = array
            else:
                np.copyto(work, array, casting='unsafe')
                source = work
            plan.update_arrays(source, out)
            try:
                plan.execute()
            finally:
                if source is not work:
                    # Do not keep a caller's array (or its larger base) alive.
                    plan.update_arrays(work, out)
        # execute() is unnormalized in both directions. Inverse inputs are
        # already forward-normalized; flux callers apply the forward scale later.
        if not inverse and normalize_forward:
            out *= 1./(nx*ny)
        return out
