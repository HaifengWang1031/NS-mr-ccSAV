"""Import each path in a fresh process without loading optional device libraries."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize('method, exports', [
    ('fourier_legendre', ['CudaFourierLegendreMHD']),
    ('fourier', ['CudaForcedFourierMHD', 'CudaFourier', 'CudaFourierMHD']),
    ('spectral', ['CudaLegendreMHD', 'CudaLegendreMHDLid', 'CudaSpectral', 'CudaSolenoidalSpectral']),
    ('mac', ['CudaMAC', 'HostHistory']),
    ('fem', ['CudaFEM']),
])
def test_public_device_types_import_without_cuda(method, exports):
    subprocess.run([sys.executable, '-B', '-c', """
import importlib
import sys
name, *exports = sys.argv[1:]
method = importlib.import_module(f'solver.{name}')
assert callable(method.create_model)
assert f'solver.{name}.cuda' not in sys.modules
device = importlib.import_module(f'solver.{name}.cuda')
assert set(exports) <= set(device.__all__)
for symbol in exports:
    assert getattr(device, symbol).__module__.startswith(device.__name__ + '.')
assert not {'cupy', 'cupyx', 'nvmath'}.intersection(sys.modules)
""", method, *exports], check=True)
