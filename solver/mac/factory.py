"""Select the execution device independently of the CPU Stokes solver."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .._backend import Backend, host_load, use_cuda

if TYPE_CHECKING:
    from ..mac_ns import MACNavierStokes
    from .cuda import CudaMAC
    from .grid import Array, MACGrid
    from .stokes import StokesBackend


def create_model(grid: MACGrid, nu: float, *, backend: Backend = 'cpu',
                 force: Array | Callable[[float], Array] | None = None,
                 stokes_backend: StokesBackend | None = None, device: int | None = None
                 ) -> MACNavierStokes | CudaMAC:
    """Build homogeneous-wall Navier–Stokes with an optional packed face load."""
    if use_cuda(backend):
        if stokes_backend is not None or callable(force):
            raise ValueError('CUDA MAC requires its own Stokes solver and a constant force')
        from .cuda import CudaMAC
        return CudaMAC(grid, nu, force=force, device=0 if device is None else device)
    if device is not None:
        raise ValueError('device requires backend="cuda"')
    from ..mac_ns import MACNavierStokes
    return MACNavierStokes(grid, nu, force=host_load(force), backend=stokes_backend)
