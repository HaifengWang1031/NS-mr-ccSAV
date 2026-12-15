"""Check direct imports even inside CUDA code paths unavailable on CPU CI."""
import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest


PROJECT = Path(__file__).resolve().parents[2]
OUTSIDE_NUMERICS = {'experiments', 'tools', 'tests', 'postprocess', 'run_support', 'h5py'}
CUDA_LIBRARIES = {'cupy', 'cupyx', 'cupy_backends', 'nvmath', 'cuda', 'nvidia'}


def _is_device_module(name: str) -> bool:
    parts = name.split('.')
    return parts[0] == 'solver_gpu' or (parts[0] == 'solver' and 'cuda' in parts[1:3])


def _factory_blocks(tree: ast.Module) -> Iterator[ast.AST]:
    """Only the public constructor and its type hints may name the local adapter."""
    for block in tree.body:
        if isinstance(block, ast.FunctionDef) and block.name == 'create_model':
            yield from ast.walk(block)
        elif isinstance(block, ast.If) and isinstance(block.test, ast.Name) and block.test.id == 'TYPE_CHECKING':
            yield from ast.walk(block)


def _violations(path: Path, source: str) -> Iterator[str]:
    package = '.'.join(path.parent.parts)
    device = _is_device_module(package)
    tree = ast.parse(source, filename=str(path))
    lazy = set(_factory_blocks(tree)) if path.name == 'factory.py' else set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            # Include imported names to catch both "from .cuda import X" and "from . import cuda".
            prefix = resolve_name('.' * node.level + (node.module or ''), package) + '.'
        elif isinstance(node, ast.Import):
            prefix = ''
        else:
            continue
        for alias in node.names:
            name = prefix + alias.name
            if node in lazy and name.startswith(package+'.cuda.'):
                continue
            root = name.partition('.')[0]
            uses_cuda = (_is_device_module(name) or root in CUDA_LIBRARIES
                         or name.split('.')[:2] == ['numba', 'cuda'])
            if root in OUTSIDE_NUMERICS or (not device and uses_cuda):
                yield f'{path}:{node.lineno} imports {name}'
            elif device and name.split('.')[:3] == ['solver', 'schemes', 'sdirk3_mrsav']:
                yield f'{path}:{node.lineno} use schemes.device_stage'


@pytest.mark.parametrize('package', ['solver', 'solver_gpu'])
def test_numerics_do_not_own_run_storage_reports_or_experiment_commands(package):
    violations = []
    for path in sorted((PROJECT/package).rglob('*.py')):
        violations.extend(_violations(path.relative_to(PROJECT), path.read_text()))
    assert not violations, '\n'.join(violations)


@pytest.mark.parametrize('source', [
    'import solver_gpu.mac', 'from solver.cuda import state', 'from solver.mac import cuda',
    'from . import cuda as backend', 'from .. import cuda', 'from .cuda.model import CudaMAC',
    'from ..fem.cuda import CudaFEM', 'import cupy as cp', 'from numba import cuda',
])
def test_cpu_cannot_import_device_code(source):
    assert list(_violations(Path('solver/mac/model.py'), source))


def test_factory_can_only_load_its_own_backend_lazily():
    path = Path('solver/mac/factory.py')
    assert list(_violations(path, 'from .cuda import CudaMAC'))
    assert list(_violations(path, 'def create_model():\n    from ..fem.cuda import CudaFEM'))
    assert not list(_violations(path, 'def create_model():\n    from .cuda import CudaMAC'))


@pytest.mark.parametrize('package', ['solver/cuda', 'solver/mac/cuda', 'solver_gpu/mac'])
def test_cuda_uses_stage_protocol_and_avoids_storage(package):
    path = Path(package)/'model.py'
    allowed = 'import cupy as cp\nfrom solver.schemes.device_stage import DeviceStage'
    assert not list(_violations(path, allowed))
    assert list(_violations(path, 'from solver.schemes import sdirk3_mrsav'))
    assert list(_violations(path, 'from run_support import source'))
