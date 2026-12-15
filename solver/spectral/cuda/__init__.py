"""Optional CUDA realization of the Dirichlet-combined Legendre model."""

from .mhd import CudaLegendreMHD
from .mhd_lid import CudaLegendreMHDLid
from .model import CudaSolenoidalSpectral, CudaSpectral

__all__ = ['CudaLegendreMHD', 'CudaLegendreMHDLid', 'CudaSpectral', 'CudaSolenoidalSpectral']
