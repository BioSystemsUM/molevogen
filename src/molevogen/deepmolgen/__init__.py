"""
DeepMolGen: Deep learning for molecular generation

This subpackage provides deep learning models for molecular generation including:
- VAE, AAE, Seq2Seq autoencoders
- Support for SMILES, SELFIES, DeepSMILES representations
- Training and evaluation utilities
"""

__version__ = "0.1.0"

# Import key modules for direct access
from molevogen.deepmolgen.representations import smUtils
from molevogen.deepmolgen import parameters
from molevogen.deepmolgen import metrics
from molevogen.deepmolgen import representations

__all__ = [
    "smUtils",
    "parameters",
    "metrics",
    "representations",
]
