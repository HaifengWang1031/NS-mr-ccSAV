"""Import each path in a fresh process without loading optional device libraries."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize('method', [
    'fourier_legendre',
    'fourier',
    'spectral',
    'mac',
    'fem',
])
def test_legacy_imports_share_public_types_without_cuda(method):
    subprocess.run([sys.executable, '-B', '-c', """
import importlib
import sys
name = sys.argv[1]
method = importlib.import_module(f'solver.{name}')
assert callable(method.create_model)
assert f'solver.{name}.cuda' not in sys.modules
new = importlib.import_module(f'solver.{name}.cuda')
legacy = importlib.import_module(f'solver_gpu.{name}')
assert set(legacy.__all__) == set(new.__all__)
for symbol in new.__all__:
    value = getattr(new, symbol)
    assert getattr(legacy, symbol) is value
    module = value.__module__.split('.')[-1]
    assert getattr(importlib.import_module(f'solver_gpu.{name}.{module}'), symbol) is value
assert not {'cupy', 'cupyx', 'nvmath'}.intersection(sys.modules)
""", method], check=True)
