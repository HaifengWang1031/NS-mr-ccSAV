"""Reuse the host eigensystem for both channel execution paths."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._backend import Backend, use_cuda
from .model import FourierLegendreMHD
from .space import ChannelSpace

if TYPE_CHECKING:
    from .cuda import CudaFourierLegendreMHD


def create_model(space: ChannelSpace | FourierLegendreMHD, *, backend: Backend = 'cpu',
                 graph: bool | None = None, device: int | None = None, **physics: Any
                 ) -> FourierLegendreMHD | CudaFourierLegendreMHD:
    """Accept a space and physical parameters, or reuse a channel or tearing model."""
    cuda = use_cuda(backend)
    if not cuda and (graph is not None or device is not None):
        raise ValueError('graph and device require backend="cuda"')
    if isinstance(space, FourierLegendreMHD):
        if physics:
            raise ValueError('Cannot replace physical parameters on a prepared model')
        cpu = space
    else:
        cpu = FourierLegendreMHD(space, **physics)
    if not cuda:
        return cpu
    from .cuda import CudaFourierLegendreMHD
    return CudaFourierLegendreMHD(cpu, graph=True if graph is None else graph,
                                  device=0 if device is None else device)
