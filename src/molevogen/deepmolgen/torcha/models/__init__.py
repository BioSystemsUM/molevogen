# models/__init__.py

from .AAE import torchAAE, mosesAAE, mosesAAEori

from .RNN import torchRNN

from .VAE import mosesVAE, mosesVAEori, torchBlaschke, torchVAE

from .AE import joaoAE, torchAE

MODELS_REGISTRY = {
    'torchAAE': torchAAE,
    'mosesAAE': mosesAAE,
    'mosesAAEori': mosesAAEori,
    'torchRNN': torchRNN,
    'mosesVAE': mosesVAE,
    'mosesVAEori': mosesVAEori,
    'torchBlaschke': torchBlaschke,
    'torchVAE': torchVAE,
    'joaoAE': joaoAE,
    'torchAE': torchAE,
}

__all__ = [
    'torchAAE',
    'mosesAAE',
    'mosesAAEori',
    'joaoAE',
    'torchAE',
    'torchRNN',
    'mosesVAE',
    'mosesVAEori',
    'torchBlaschke',
    'torchVAE',
    'MODELS_REGISTRY'
]
