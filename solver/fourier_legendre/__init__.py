"""Strongly solenoidal Fourier–Legendre spaces for planar channels."""
from .space import ChannelSpace
from .model import ChannelState, FourierLegendreMHD
from .tearing import TearingModel, TearingParameters

__all__ = ['ChannelSpace', 'ChannelState', 'FourierLegendreMHD', 'TearingModel', 'TearingParameters']
