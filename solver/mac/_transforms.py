"""Orthonormal SciPy real transforms on the two MAC spatial axes."""
from typing import Literal

from scipy import fft

from .grid import Array

TensorTransform = Literal['dct2', 'dst1', 'dst2']
TensorAxes = tuple[TensorTransform, TensorTransform]
_TYPES = {'dct2': 2, 'dst1': 1, 'dst2': 2}


class TensorTransforms:
    """Keep the SciPy worker count local to this solver."""

    def __init__(self, workers: int) -> None:
        self._workers = workers

    def transform(self, values: Array, kinds: TensorAxes, *, inverse: bool, overwrite: bool) -> Array:
        for axis, kind in enumerate(kinds):
            if kind == 'dct2':
                transform = fft.idct if inverse else fft.dct
            else:
                transform = fft.idst if inverse else fft.dst
            values = transform(values, type=_TYPES[kind], axis=axis, norm='ortho',
                               overwrite_x=overwrite or axis > 0, workers=self._workers)
        return values
