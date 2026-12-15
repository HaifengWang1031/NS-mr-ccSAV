"""Construct closed Taylor–Hood models directly on the selected backend."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .._backend import Backend, host_load, use_cuda
from .space import MeshSpace, Space

if TYPE_CHECKING:
    from .cuda import CudaFEM
    from .model import FEMModel
    from .space import Array


def create_model(space: Space | MeshSpace, nu: float, *, backend: Backend = 'cpu',
                 force: Array | Callable[[float], Array] | None = None,
                 tolerance: float = 1e-9, device: int | None = None) -> FEMModel | CudaFEM:
    """Use free Riesz coefficients for the force and weak loads during stepping."""
    if not isinstance(space, (Space, MeshSpace)):
        raise TypeError('Expected closed Space or MeshSpace. Use OpenFlowModel for cylinder flow.')
    if use_cuda(backend):
        from .cuda import CudaFEM
        return CudaFEM(space, nu, force=force, device=0 if device is None else device,
                       tolerance=tolerance)
    if device is not None:
        raise ValueError('device requires backend="cuda"')
    from .model import FEMModel
    return FEMModel(space, nu, force=host_load(force), tolerance=tolerance, fem_load_mode='weak')
