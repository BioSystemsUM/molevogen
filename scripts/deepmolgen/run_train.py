""" Main script to run the training of the model. """

from molevogen.deepmolgen import parameters
from molevogen.deepmolgen.torcha import main_torch


configs = parameters.getBaseParams()

main_torch.mainTrain(configs)
