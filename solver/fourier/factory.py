"""Periodic single-coefficient models, with explicit equation selection."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from .._backend import Backend, host_load, use_cuda

if TYPE_CHECKING:
    from .cuda import CudaForcedFourierMHD, CudaFourier, CudaFourierMHD
    from .forced_mhd import ForcedFourierMHD
    from .mhd import FourierMHD
    from .model import FourierModel
    from .space import FourierSpace

    type _Model = (FourierModel | FourierMHD | ForcedFourierMHD
                   | CudaFourier | CudaFourierMHD | CudaForcedFourierMHD)


def create_model(space: FourierSpace, *, backend: Backend = 'cpu',
                 equation: Literal['ns', 'mhd', 'forced'] = 'ns', **options: Any) -> _Model:
    """Pass nu for NS, nu/eta for MHD, or nu_plus/nu_minus/force for forced MHD."""
    if equation not in ('ns', 'mhd', 'forced'):
        raise ValueError(f'Unsupported Fourier equation: {equation!r}')
    if use_cuda(backend):
        from .cuda import CudaForcedFourierMHD, CudaFourier, CudaFourierMHD
        if equation == 'forced':
            return CudaForcedFourierMHD(space, **options)
        if equation == 'mhd':
            return CudaFourierMHD(space, **options)
        return CudaFourier(space, **options)
    from .forced_mhd import ForcedFourierMHD
    from .mhd import FourierMHD
    from .model import FourierModel
    if equation == 'forced':
        return ForcedFourierMHD(space, **options)
    if equation == 'mhd':
        return FourierMHD(space, **options)
    options['force'] = host_load(options.get('force'))
    return FourierModel(space, **options)
