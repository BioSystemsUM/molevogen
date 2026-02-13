""" Main script to test run the training of the model with char_level tokenization. """

from pathlib import Path
from molevogen.deepmolgen import parameters
from molevogen.deepmolgen.torcha import main_torch

basePath = Path(__file__).parent.parent.parent
config = "configs/deepmolgen/test_configs/test_train_char_level.yaml"

configPath = str(basePath / config)

configs = parameters.getBaseParams(configPath)

main_torch.mainTrain(configs)
