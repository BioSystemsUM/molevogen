# models/AE/__init__.py
from .joao_ae import joaoAE
from .torch_ae import torchAE

__all__ = [
    'joaoAE',
    'torchAE'
]