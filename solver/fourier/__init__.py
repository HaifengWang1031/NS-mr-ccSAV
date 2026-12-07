"""Independent doubly periodic Fourier–Leray discretization."""
from .space import FourierSpace
from .model import FourierModel
from .mhd import FourierMHD, MHDState
from .qg import FourierQG, QGState

__all__ = ['FourierSpace', 'FourierModel', 'FourierMHD', 'MHDState', 'FourierQG', 'QGState']
