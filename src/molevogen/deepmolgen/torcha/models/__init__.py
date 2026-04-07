# models/__init__.py

from .AAE import torchAAE, mosesAAE

from .RNN import torchRNN

from .VAE import mosesVAE, mosesVAEori, torchBlaschke, torchVAE, torchTransformerVAE

from .AE import joaoAE, torchAE

MODELS_REGISTRY = {
    'torchAAE': torchAAE,
    'mosesAAE': mosesAAE,
    'torchRNN': torchRNN,
    'mosesVAE': mosesVAE,
    'mosesVAEori': mosesVAEori,
    'torchBlaschke': torchBlaschke,
    'torchVAE': torchVAE,
    'torchTransformerVAE': torchTransformerVAE,
    'joaoAE': joaoAE,
    'torchAE': torchAE,
}

__all__ = [
    'torchAAE',
    'mosesAAE',
    'joaoAE',
    'torchAE',
    'torchRNN',
    'mosesVAE',
    'mosesVAEori',
    'torchBlaschke',
    'torchVAE',
    'torchTransformerVAE',
    'MODELS_REGISTRY'
]
