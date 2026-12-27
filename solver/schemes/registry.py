"""Explicit identities and storage/estimator metadata for implemented time schemes."""
from dataclasses import dataclass
from collections.abc import Callable

from ..core import Scheme
from ._sdirk_step import TableSDIRK
from .sdirk_coefficients import sdirk_table
from .imex_euler import IMEXEuler
from .imex_euler_mrsav import IMEXEulerMRSAV
from .sdirk2 import SDIRK2
from .sdirk2_mrsav import SDIRK2MRSAV
from .sdirk3 import SDIRK3
from .sdirk3_mrsav import SDIRK3MRSAV
from .sdirk74 import SDIRK74, SDIRK74MRSAV


@dataclass(frozen=True)
class SchemeInfo:
    order: int
    n_stages: int
    n_roots: int
    estimator_order: int | None
    pressure_semantics: str = 'incremental_stage_multiplier_mean_zero'
    n_corrections: int = 0


# Explicit names always retain their coefficients. Defaults only affect new selections.
_DEFAULT_PLAIN = {1: 'imex_euler', 2: 'sdirk2_3e', 3: 'sdirk3_4t', 4: 'sdirk74_mom'}


def default_scheme_name(order: int, *, sav: bool = True) -> str:
    """Concrete name to write into the run configuration before starting a new CPU run."""
    if type(order) is not int or order not in _DEFAULT_PLAIN:
        raise ValueError('Expected an SDIRK order from 1 to 4')
    return _DEFAULT_PLAIN[order] + ('_mrsav' if sav else '')


# Keep the research sweep at its historical two orders, two variants per order.
DEFAULT_SCHEMES = tuple(default_scheme_name(p, sav=sav) for p in (2, 3) for sav in (False, True))
LEGACY_DEFAULT_SCHEMES = ('sdirk2', 'sdirk2_mrsav', 'sdirk3', 'sdirk3_mrsav')
_INFO = {
    'sdirk2': SchemeInfo(2, 2, 3, 2),
    'sdirk2_mrsav': SchemeInfo(2, 2, 3, 2, n_corrections=1),
    'sdirk3': SchemeInfo(3, 4, 5, 3),
    'sdirk3_mrsav': SchemeInfo(3, 4, 5, 3, n_corrections=2),
    'imex_euler': SchemeInfo(1, 1, 1, None, 'euler_step_multiplier_mean_zero'),
    'imex_euler_mrsav': SchemeInfo(1, 1, 1, None, 'euler_step_multiplier_mean_zero', n_corrections=1),
    'sdirk74': SchemeInfo(4, 7, 7, None),
    'sdirk74_mrsav': SchemeInfo(4, 7, 7, None, n_corrections=3),
}
_FACTORIES: dict[str, Callable[[float], Scheme]] = {
    'sdirk2': lambda gamma: SDIRK2(),
    'sdirk2_mrsav': lambda gamma: SDIRK2MRSAV(gamma),
    'sdirk3': lambda gamma: SDIRK3(),
    'sdirk3_mrsav': lambda gamma: SDIRK3MRSAV(gamma),
    'imex_euler': lambda gamma: IMEXEuler(),
    'imex_euler_mrsav': lambda gamma: IMEXEulerMRSAV(gamma),
    'sdirk74': lambda gamma: SDIRK74(),
    'sdirk74_mrsav': lambda gamma: SDIRK74MRSAV(gamma),
}


def _register_pair(base: str, tag: str) -> None:
    table = sdirk_table(tag)
    p, s = table.order, table.stages
    _INFO[base] = SchemeInfo(p, s, 2*p-1, p)
    _INFO[base+'_mrsav'] = SchemeInfo(p, s, 2*p-1, p, n_corrections=p-1)
    _FACTORIES[base] = lambda gamma: TableSDIRK(base, table)
    _FACTORIES[base+'_mrsav'] = lambda gamma: TableSDIRK(base+'_mrsav', table, gamma)


_register_pair('sdirk2_3e', '2S3e')
_register_pair('sdirk3_4t', 'old43T')
_register_pair('sdirk3_7m', '3S7m')
_register_pair('sdirk74_mom', 'old74Smom')
SCHEMES = tuple(_INFO)


def scheme_info(name: str) -> SchemeInfo:
    try:
        return _INFO[name]
    except KeyError as error:
        raise ValueError(f'Unknown scheme: {name}') from error


def make_scheme(name: str, gamma: float = 1.) -> Scheme:
    scheme_info(name)
    return _FACTORIES[name](gamma)


def make_default_scheme(order: int = 3, gamma: float = 1., *, sav: bool = True) -> Scheme:
    """Select the accuracy-oriented CPU pair. For replay, use make_scheme with its saved name."""
    return make_scheme(default_scheme_name(order, sav=sav), gamma)
