import warnings

warnings.filterwarnings("ignore")

import os

# Suppress TensorFlow CUDA noise before TF is imported.
# TF GPU is disabled explicitly below anyway (PyTorch owns the GPU).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # hide GPU from TF at init

import argparse
import random
import tensorflow as tf

tf.config.experimental.set_visible_devices([], "GPU")

# Restore CUDA visibility for PyTorch (will be overridden per-run by the config)
del os.environ["CUDA_VISIBLE_DEVICES"]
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
parser.add_argument(
    "--configPath",
    type=str,
    nargs="?",
    required=True,
    help="Path to the configuration file (JSON or YAML).",
)
parser.add_argument("--gpu", type=int, nargs="?", const=0)
args, unknown = parser.parse_known_args()
configPath = args.configPath


gpu = args.gpu
if gpu is None:
    gpu = 0


if configPath.endswith((".yaml", ".yml")):
    configs = get_config_from_yaml(configPath)
else:
    configs = get_config_from_json(configPath)

# Ensure configuration loaded successfully
assert configs is not None, f"Failed to load configuration from {configPath}"

# --- Config summary ---
print(f"\n{'='*60}")
print(f"  Config : {configPath}")
print(f"  Case   : {configs.get('case', '?')}")
print(f"  Model  : {configs.get('model', '?')}   epoch={configs.get('checkpoint_epoch', '?')}")
print(f"  Algo   : {configs.get('algorithm', '?')}   pop={configs.get('init_pop_size', '?')}   gens={configs.get('generations', '?')}")
print(f"  MultiObj: {configs.get('multi_objective', False)}")
print(f"  Repeats : {configs.get('repeats', '?')}")
print(f"  GPU    : {configs.get('gpu', '?')}   threads={configs.get('threads', '?')}")
print(f"  Temperature : {configs.get('temperature', '?')}")
print(f"{'='*60}\n")

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


if isinstance(configs.case, list):
    for caseStud in configs.case:
        case = globals()[caseStud](configs)
        case.run_case()
else:
    case = globals()[configs.case](configs)
    case.run_case()
