from molevogen.molevo.predictiveModels.npModel import natural_product_score
import tensorflow as tf
import numpy as np
import random
import pickle
import json
from datetime import datetime
from .utilities import Bunch
import yaml

import keras.backend as K
from keras.losses import binary_crossentropy
from keras.models import model_from_json, load_model
import os

from .checkpoint_utils import find_epoch_checkpoint, resolve_deepmolgen_results

ROOT_DIR = os.path.dirname(__file__) + "/"


def from_root(file_path):
    return os.path.join(ROOT_DIR, file_path)


# load json
def _resolve_config_path(file_path):
    """Resolve config path: try as-is (absolute or CWD-relative) first, then ROOT_DIR-relative."""
    if os.path.isabs(file_path) and os.path.exists(file_path):
        return file_path
    if os.path.exists(file_path):
        return os.path.abspath(file_path)
    root_path = from_root(file_path)
    if os.path.exists(root_path):
        return root_path
    raise FileNotFoundError(f"Config file not found: tried '{file_path}' and '{root_path}'")


def get_config_from_json(json_file):
    try:
        resolved = _resolve_config_path(json_file)
        with open(resolved, 'r') as config_file:
            config_dict = json.load(config_file)
        configs = Bunch(config_dict)

        configs["time"] = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

        configs["docker"] = configs.get("docker", False)
        configs["basePath"] = "/sweetea/sweetea/" if configs["docker"] else ROOT_DIR

        return configs

    except Exception as e:
        print(f"Error loading JSON configuration: {e}")
        return None


def get_config_from_yaml(yaml_file):
    try:
        resolved = _resolve_config_path(yaml_file)
        with open(resolved, 'r') as config_file:
            config_dict = yaml.load(config_file, Loader=yaml.FullLoader)
        configs = Bunch(config_dict)

        configs["time"] = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

        configs["docker"] = configs.get("docker", False)
        configs["basePath"] = "/sweetea/sweetea/" if configs["docker"] else ROOT_DIR

        return configs

    except Exception as e:
        print(f"Error loading YAML configuration: {e}")
        return None


def save_config_to_json(configs, path):
    with open(path, 'w') as config_file:
        json.dump(configs, config_file, indent=4)


def loadGenerativeModels(config):
    from molevogen.deepmolgen.torcha import models
    import torch

    # --- New path: load directly from deepmolgen results directory ---
    deepmolgen_results_dir = config.get("deepmolgen_results_dir", None)
    if deepmolgen_results_dir is not None:
        # Resolve to absolute path (relative to basePath if not absolute)
        if not os.path.isabs(deepmolgen_results_dir):
            deepmolgen_results_dir = os.path.join(config["basePath"], deepmolgen_results_dir)

        checkpoint_epoch = config.get("checkpoint_epoch", None)
        configs_pkl_path, encoder_path, decoder_path = resolve_deepmolgen_results(
            deepmolgen_results_dir, epoch=checkpoint_epoch)

        print(f"Loading from deepmolgen results: {deepmolgen_results_dir}")
        print(f"  Epoch: {checkpoint_epoch or 'latest'}")

        modelConfigs = pickle.load(open(configs_pkl_path, "rb", -1))

        model_name = config["model"].split("_")[0]
        model_class = getattr(models, model_name)
        mModel = model_class(batchSize=modelConfigs[0],
                             notation=modelConfigs[1],
                             strLength=modelConfigs[2],
                             configs={})

        print("Creating model...")
        mModel.createModel(modelDir=[encoder_path, decoder_path])
        print("Model created successfully.")
        if torch.cuda.is_available():
            for modelPart in mModel.getModel():
                modelPart.cuda()
        else:
            for modelPart in mModel.getModel():
                modelPart.to('cpu')
        print("Model fully loaded.")
        return mModel

    # --- Legacy path: explicit modelConfigs + modelPath ---
    modelConfigs = pickle.load(
        open(config["basePath"] + config.modelConfigs, "rb", -1))

    model_name = config["model"].split("_")[0]

    # This will find models.AAE, models.VAE, etc.
    model_class = getattr(models, model_name)
    mModel = model_class(batchSize=modelConfigs[0],
                         notation=modelConfigs[1],
                         strLength=modelConfigs[2],
                         configs={})

    # modelPath in your config is a list-of-pairs; take the first pair
    mp = config["modelPath"]
    if isinstance(mp, list) and len(mp) > 0 and isinstance(mp[0], list):
        enc_rel, dec_rel = mp[0][0], mp[0][1]
    elif isinstance(mp, list) and len(mp) == 2 and all(isinstance(x, str) for x in mp):
        enc_rel, dec_rel = mp[0], mp[1]
    else:
        raise ValueError(
            "Unexpected modelPath format; expected pair or list-of-pairs")

    # Build absolute patpredictiveModelsh to one of the pair (helper expects a full path)
    enc_base = os.path.join(config["basePath"], enc_rel)

    # Use discovery helper: prefer state+meta inside epoch_N/ (if present), else fallback
    encoder_path, decoder_path = find_epoch_checkpoint(enc_base, epoch=None)

    print("Creating model...")
    mModel.createModel(modelDir=[encoder_path, decoder_path])
    print("Model created successfully.")
    if torch.cuda.is_available():
        for modelPart in mModel.getModel():
            modelPart.cuda()
    else:
        for modelPart in mModel.getModel():
            modelPart.to('cpu')
    print("Model fully loaded.")
    return mModel

# def loadSweetModels(config):
#     #SVM
#     SVM = pickle.load(open(config["basePath"] + config["svmSweet"], 'rb'))
#     #RF
#     RF = pickle.load(open(config["basePath"] + config["rfSweet"], 'rb'))
#     #DNN
#     DNN = load_model(config["basePath"] + config["dnnSweet"])
#     DNN.compile(loss='binary_crossentropy',
#                 optimizer='adam',
#                 metrics=['accuracy'])
#     return SVM, RF, DNN

# def loadSweetLargeEnsemble(config):
#     parentDir = config["basePath"] + config["ensembleSweet"]
#     models_sciKit, models_keras = [],[]

#     for modelDir in [parentDir + d for d in os.listdir(parentDir)]:

#         if modelDir.endswith("sav"):
#             models_sciKit.append(pickle.load(open(modelDir, 'rb')))

#         elif modelDir.endswith("h5"):
#             models_keras.append(load_model_tf(modelDir, compile = False))

#     return models_sciKit, models_keras


def loadEnsemblePaths(config):
    parentDir = config["basePath"]

    list_of_model_paths = [os.path.join(parentDir, "predictiveModels/latestEnsemble/stratified_split/2d", "SelectFromModelFS_rf_model"),
                           os.path.join(
                               parentDir, "predictiveModels/latestEnsemble/stratified_split/ecfp8", "all_rf_model"),
                           os.path.join(
                               parentDir, "predictiveModels/latestEnsemble/stratified_split/rdk", "KbestFS_rf_model"),
                           os.path.join(parentDir, "predictiveModels/latestEnsemble/stratified_split/rdk",
                                        "SelectFromModelFS_rf_model"),
                           os.path.join(
                               parentDir, "predictiveModels/latestEnsemble/stratified_split/atompair_fp", "KbestFS_rf_model")
                           ]

    models_folder_path = os.path.join(
        parentDir, "predictiveModels/latestEnsemble/stratified_split/")

    return list_of_model_paths, models_folder_path


def loadNaturalLikenessModel():
    model = natural_product_score.readNPModel()
    return lambda suppl: natural_product_score.processMols(model, suppl)


def build_masked_loss(loss_function):
    def masked_loss_function(y_true, y_pred):
        mask = K.cast(K.not_equal(y_true, -1), K.floatx())
        return loss_function(y_true*mask, y_pred*mask)
    return masked_loss_function


def _rebuild_sequential_from_json(model_config):
    """Rebuild a Keras 2 Sequential model in Keras 3 from its JSON config dict."""
    from keras.models import Sequential
    from keras.layers import Dense, BatchNormalization, Dropout

    layer_builders = {
        'Dense': lambda cfg, input_shape: Dense(
            units=cfg['units'], activation=cfg['activation'],
            **({"input_shape": input_shape} if input_shape else {})),
        'BatchNormalization': lambda cfg, _: BatchNormalization(),
        'Dropout': lambda cfg, _: Dropout(rate=cfg['rate']),
    }

    layers_cfg = model_config['config']['layers']
    build_shape = model_config['config'].get('build_input_shape')
    input_shape = tuple(build_shape[1:]) if build_shape else None

    model = Sequential()
    for i, layer_cfg in enumerate(layers_cfg):
        cls_name = layer_cfg['class_name']
        builder = layer_builders.get(cls_name)
        if builder is None:
            raise ValueError(f"Unsupported layer type in tox model: {cls_name}")
        model.add(builder(layer_cfg['config'], input_shape if i == 0 else None))
    return model


def loadToxicityModels(config):

    json_path = config["basePath"] + config["toxModelJsonPath"]
    with open(json_path, 'r') as f:
        loadedModelJson = f.read()

    # Try native model_from_json first; fall back to manual rebuild for Keras 2→3
    try:
        loadedModel = model_from_json(loadedModelJson)
    except TypeError:
        model_config = json.loads(loadedModelJson)
        loadedModel = _rebuild_sequential_from_json(model_config)

    # load weights into new model
    loadedModel.load_weights(
        config["basePath"] + config["toxModelWeightsPath"])
    loadedModel.compile(optimizer='adam', loss=build_masked_loss(
        binary_crossentropy), metrics=['accuracy'])
    return loadedModel
