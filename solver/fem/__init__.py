"""Consistent-mass Taylor–Hood models for closed and fixed-inlet open flow."""
from .cylinder import CylinderSpace
from .model import FEMModel
from .open_flow import OpenFlowModel
from .space import MeshSpace, Space
from .factory import create_model

__all__ = ['create_model', 'FEMModel', 'OpenFlowModel', 'MeshSpace', 'CylinderSpace', 'Space']
