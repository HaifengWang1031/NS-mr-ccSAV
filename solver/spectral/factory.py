"""Build one rectangular Legendre model without assembling the other backend."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from .._backend import Backend, host_load, use_cuda

if TYPE_CHECKING:
    from .assembly import Space
    from .cuda import CudaLegendreMHD, CudaLegendreMHDLid, CudaSolenoidalSpectral, CudaSpectral
    from .mhd import LegendreMHD
    from .mhd_lid import LegendreMHDLid
    from .model import SpectralModel
    from .solenoidal_model import SolenoidalModel

    type _Model = (SpectralModel | SolenoidalModel | LegendreMHD | LegendreMHDLid
                   | CudaSpectral | CudaSolenoidalSpectral | CudaLegendreMHD | CudaLegendreMHDLid)


def create_model(space: Space, nu: float, *, backend: Backend = 'cpu',
                 equation: Literal['ns', 'solenoidal', 'mhd', 'mhd_lid'] = 'ns', **options: Any) -> _Model:
    """NS defaults to the mixed formulation. Select solenoidal for the curl basis."""
    if equation not in ('ns', 'solenoidal', 'mhd', 'mhd_lid'):
        raise ValueError(f'Unsupported Legendre equation: {equation!r}')
    if use_cuda(backend):
        from .cuda import CudaLegendreMHD, CudaLegendreMHDLid, CudaSolenoidalSpectral, CudaSpectral
        if equation == 'mhd_lid':
            return CudaLegendreMHDLid(space, nu, **options)
        if equation == 'mhd':
            return CudaLegendreMHD(space, nu, **options)
        if equation == 'solenoidal':
            return CudaSolenoidalSpectral(space, nu, **options)
        return CudaSpectral(space, nu, **options)
    from .mhd import LegendreMHD
    from .mhd_lid import LegendreMHDLid
    from .model import SpectralModel
    from .solenoidal_model import SolenoidalModel
    options['force'] = host_load(options.get('force'))
    if equation == 'mhd_lid':
        return LegendreMHDLid(space, nu, **options)
    if equation == 'mhd':
        return LegendreMHD(space, nu, **options)
    if equation == 'solenoidal':
        return SolenoidalModel(space, nu, **options)
    return SpectralModel(space, nu, **options)
