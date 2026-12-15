"""Shared construction rules. Backend selection happens once, before stepping."""
from typing import Any, Literal

type Backend = Literal['cpu', 'cuda']


def use_cuda(backend: Backend) -> bool:
    if backend not in ('cpu', 'cuda'):
        raise ValueError(f'Expected backend="cpu" or "cuda", got {backend!r}')
    return backend == 'cuda'


def host_load(force: Any) -> Any:
    """CPU constructors take force(t), while GPU models can store a constant once."""
    if force is None or callable(force):
        return force
    constant = force.copy()
    return lambda t: constant
