# Minimal rdkit stubs for Pylance
# Re-export commonly used submodules so `from rdkit import Chem` works
from . import Chem as Chem
from . import Descriptors as Descriptors
from . import QED as QED
from . import Draw as Draw
from . import DataStructs as DataStructs
from . import rdFingerprintGenerator as rdFingerprintGenerator
