"""Optional CUDA realization of the Dirichlet-combined Legendre model."""

from .model import CudaSolenoidalSpectral, CudaSpectral

__all__ = ['CudaSpectral', 'CudaSolenoidalSpectral']
