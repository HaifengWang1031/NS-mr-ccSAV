"""Keep grid-only readers independent of numerical model construction."""
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .factory import create_model

__all__ = ['create_model']


def __getattr__(name: str) -> Any:
    if name == 'create_model':
        from .factory import create_model
        return create_model
    raise AttributeError(name)
