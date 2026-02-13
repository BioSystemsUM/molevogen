# torcha/__init__.py

from .base_notation import baseNotation
from .smiles_notation import SMILESnotation
from .selfies_notation import SELFIESnotation
from .deepsmiles_notation import deepSMILESnotation

NOTATIONS_REGISTRY = {
    'baseNotation': baseNotation,
    'SMILESnotation': SMILESnotation,
    'SELFIESnotation': SELFIESnotation,
    'deepSMILESnotation': deepSMILESnotation
}

__all__ = [
    'baseNotation',
    'SMILESnotation',
    'SELFIESnotation',
    'deepSMILESnotation'
]