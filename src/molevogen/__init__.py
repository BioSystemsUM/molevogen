"""
MolEvoGen: Molecular Evolution and Generation Toolkit

A comprehensive Python toolkit combining deep learning and evolutionary 
algorithms for molecular generation, optimization, and design.
"""

__version__ = "0.1.0"
__author__ = "BiSBi Group"

# Import subpackages for easy access
from molevogen import deepmolgen
from molevogen import molevo

__all__ = [
    "deepmolgen",
    "molevo",
    "__version__",
]
