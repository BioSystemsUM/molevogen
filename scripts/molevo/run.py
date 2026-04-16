import warnings
warnings.filterwarnings('ignore')

import os

import argparse
import random
import tensorflow as tf
tf.config.experimental.set_visible_devices([], 'GPU')
import numpy as np


from rdkit import RDLogger


from molevogen.deepmolgen import smUtils
from molevogen.molevo.utils.loadModels import get_config_from_json, get_config_from_yaml
from molevogen.molevo.caseStudies import *

# Suppress RDKit warnings
lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)  # Only critical messages will be shown




# Set seeds
random.seed(42) 
np.random.seed(42)
try:
    tf.random.set_seed(42)
except AttributeError:
    tf.compat.v1.set_random_seed(42)
smUtils.setSeed(42)


parser = argparse.ArgumentParser()
parser.add_argument('--configPath', type=str, nargs='?', required=True, help="Path to the configuration file (JSON or YAML).")
parser.add_argument('--gpu', type=int, nargs='?', const=0)
args, unknown = parser.parse_known_args()
configPath = args.configPath


gpu = args.gpu
if gpu is None:
    gpu = 0


if configPath.endswith(('.yaml', '.yml')):
    configs = get_config_from_yaml(configPath)
else:
    configs = get_config_from_json(configPath)

# Ensure configuration loaded successfully 
assert configs is not None, f"Failed to load configuration from {configPath}"

print(configPath)
print(configs)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


if isinstance(configs.case, list):
    for caseStud in configs.case:
        case = globals()[caseStud](configs)
        case.run_case()
else:
    case = globals()[configs.case](configs)
    case.run_case()
