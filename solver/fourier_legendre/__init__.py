"""Strongly solenoidal Fourier–Legendre spaces for planar channels."""
from .space import ChannelSpace
from .model import ChannelState, FourierLegendreMHD
from .tearing import TearingModel, TearingParameters
from .factory import create_model

__all__ = ['create_model', 'ChannelSpace', 'ChannelState', 'FourierLegendreMHD', 'TearingModel', 'TearingParameters']
