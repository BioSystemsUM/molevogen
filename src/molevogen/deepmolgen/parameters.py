from . import metrics as deepGenMetrics
import os
import glob as _glob
import json
import torch
import argparse
from datetime import datetime

from molevogen.deepmolgen.torcha.models import MODELS_REGISTRY, torchAE


# Get the absolute path of the script
script_path = os.path.abspath(__file__)


# Get the folder containing the script
folder_path = os.path.dirname(script_path) + "/"


def find_project_root(start_path=None):
    """
    Find the project root by looking for pyproject.toml or .git directory.
    Returns absolute path to project root.
    """
    if start_path is None:
        start_path = os.getcwd()

    current = os.path.abspath(start_path)

    # Look for marker files that indicate project root
    markers = ['pyproject.toml', 'setup.py', '.git', 'environment.yml']

    while True:
        # Check if any marker exists in current directory
        if any(os.path.exists(os.path.join(current, marker)) for marker in markers):
            return current

        # Move up one directory
        parent = os.path.dirname(current)

        # Reached filesystem root
        if parent == current:
            # Fallback to current working directory
            return os.getcwd()

        current = parent


def datasetPaths(dataset, basePath):
    _project_root = find_project_root(basePath)

    # 1. Check common locations for a data directory matching the dataset name
    for base in [basePath, _project_root]:
        for candidate in [
            os.path.join(base, "data", dataset),           # data/<dataset>/
            os.path.join(base, "data"),                     # data/ (flat)
        ]:
            if os.path.isdir(candidate):
                # Look for train/test file pairs inside the directory
                for pattern_train, pattern_val in [
                    (f"{dataset}_train.smi",  f"{dataset}_test.smi"),
                    (f"{dataset}_train.smiles", f"{dataset}_test.smiles"),
                    (f"{dataset}_train_padded.smi", f"{dataset}_test_padded.smi"),
                    (f"{dataset}_train_SMILES_padded.smi", f"{dataset}_test_SMILES_padded.smi"),
                    (f"{dataset}_train_SMILES_lenTR_padded.smi", f"{dataset}_test_SMILES_lenTR_padded.smi"),
                ]:
                    t = os.path.join(candidate, pattern_train)
                    v = os.path.join(candidate, pattern_val)
                    if os.path.isfile(t) and os.path.isfile(v):
                        return t, v

    # 2. Dataset is an explicit file path
    if dataset is not None and os.path.exists(dataset):
        return dataset, dataset

    raise FileNotFoundError(
        f"Dataset '{dataset}' not found. Searched under "
        f"{basePath}data/ and {_project_root}/data/."
    )


def readFileParams(configPath=""):
    if configPath == "":
        parser = argparse.ArgumentParser()
        parser.add_argument('--configPath', type=str, nargs='?',
                            const="./configs/test_train_configs.json")
        args, _ = parser.parse_known_args()
        configPath = args.configPath

    if not configPath:
        raise FileNotFoundError("No config file specified.")

    with open(configPath, "r", encoding="utf-8") as configFile:
        # Support both JSON and YAML configs
        if configPath.endswith(('.yaml', '.yml')):
            try:
                import yaml
                configs = yaml.safe_load(configFile)
            except ImportError as exc:
                raise ImportError(
                    "PyYAML not installed. Install with 'pip install pyyaml' to use YAML configs") from exc
        else:
            configs = json.load(configFile)

    # Remember which config file was used (useful for reproducibility)
    configs["_configPath"] = os.path.abspath(configPath)

    return configs


def getBaseParams(configPath=""):
    """ 
    Get base parameters from file and CLI. If not specified, use default values.

    configPath: path to config file. 

    returns: dictionary with parameters.
    """

    # Read file params
    configs = readFileParams(configPath)

    # Set default params
    configs["gpu"] = configs.get("gpu", 0)
    configs["task"] = configs.get("task", "train")
    configs["model"] = configs.get("model", "mosesVAE")
    configs["docker"] = configs.get("docker", False)
    configs["threads"] = configs.get("threads", 6)
    configs["notation"] = configs.get("notation", "SMILESnotation")

    # Tokenization configuration (new)
    configs["tokenization"] = configs.get("tokenization", {})
    configs["tokenization"]["method"] = configs["tokenization"].get(
        "method", "fixed_vocab")
    configs["tokenization"]["smilespe_vocab_path"] = configs["tokenization"].get(
        "smilespe_vocab_path", None)

    # Backward compatibility: if vocabFromTraining is set, map to tokenization method
    if "vocabFromTraining" in configs:
        if configs["vocabFromTraining"]:
            configs["tokenization"]["method"] = "char_level"
        else:
            configs["tokenization"]["method"] = "fixed_vocab"

    # Preprocessing configuration (new)
    configs["preprocessing"] = configs.get("preprocessing", {})
    configs["preprocessing"]["padding"] = configs["preprocessing"].get(
        "padding", True)
    configs["preprocessing"]["canonicalize"] = configs["preprocessing"].get(
        "canonicalize", False)
    configs["preprocessing"]["remove_stereochemistry"] = configs["preprocessing"].get(
        "remove_stereochemistry", False)
    configs["preprocessing"]["filter_invalid"] = configs["preprocessing"].get(
        "filter_invalid", True)

    # Read CLI params
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, nargs='?', const=0)
    parser.add_argument('--model', type=str, nargs='?', const="mosesVAE")
    parser.add_argument('--docker', action='store_true')
    parser.add_argument('--threads', type=int, nargs='?', const=6)
    parser.add_argument('--notation', type=str, nargs='?')

    # Tokenization arguments (new)
    parser.add_argument('--tokenization_method', type=str, nargs='?',
                        choices=['fixed_vocab', 'char_level', 'atomwise', 'smilespe'],
                        help='Tokenization method: fixed_vocab, char_level, atomwise, or smilespe')
    parser.add_argument('--smilespe_vocab_path', type=str, nargs='?',
                        help='Path to SMILES-PE vocabulary file')

    # Preprocessing arguments (new)
    parser.add_argument('--no_padding', action='store_true',
                        help='Disable padding (use variable-length sequences)')
    parser.add_argument('--canonicalize', action='store_true',
                        help='Canonicalize SMILES strings')
    parser.add_argument('--remove_stereochemistry', action='store_true',
                        help='Remove stereochemistry information')
    parser.add_argument('--no_filter_invalid', action='store_true',
                        help='Do not filter invalid SMILES')

    # Backward compatibility
    parser.add_argument('--vocabFromTraining', type=str, nargs='?', const=True)

    args, _ = parser.parse_known_args()

    gpu = args.gpu
    model = args.model
    docker = args.docker
    threads = args.threads
    notation = args.notation
    vocab_from_training = args.vocabFromTraining

    # New arguments
    tokenization_method = args.tokenization_method
    smilespe_vocab_path = args.smilespe_vocab_path
    no_padding = args.no_padding
    canonicalize = args.canonicalize
    remove_stereochemistry = args.remove_stereochemistry
    no_filter_invalid = args.no_filter_invalid

    # Override file params with CLI params
    if gpu is not None:
        configs["gpu"] = gpu
    if model is not None:
        configs["model"] = model
    if docker:
        configs["docker"] = docker
    if threads is not None:
        configs["threads"] = threads
    if notation is not None:
        configs["notation"] = notation

    # Tokenization overrides
    if tokenization_method is not None:
        configs["tokenization"]["method"] = tokenization_method
    if smilespe_vocab_path is not None:
        configs["tokenization"]["smilespe_vocab_path"] = smilespe_vocab_path

    # Preprocessing overrides
    if no_padding:
        configs["preprocessing"]["padding"] = False
    if canonicalize:
        configs["preprocessing"]["canonicalize"] = True
    if remove_stereochemistry:
        configs["preprocessing"]["remove_stereochemistry"] = True
    if no_filter_invalid:
        configs["preprocessing"]["filter_invalid"] = False

    # Backward compatibility
    if vocab_from_training is not None:
        if vocab_from_training:
            configs["tokenization"]["method"] = "char_level"
        else:
            configs["tokenization"]["method"] = "fixed_vocab"

    if configs["docker"]:
        configs["basePath"] = "/deepgen/deepmolgen/deepmolgen/"
    else:
        configs["basePath"] = folder_path

    # Resolve relative paths to absolute paths based on project root
    project_root = find_project_root()
    if "trainPath" in configs and not os.path.isabs(configs["trainPath"]):
        configs["trainPath"] = os.path.abspath(
            os.path.join(project_root, configs["trainPath"]))
    if "validationPath" in configs and not os.path.isabs(configs["validationPath"]):
        configs["validationPath"] = os.path.abspath(
            os.path.join(project_root, configs["validationPath"]))

    ## Set GPU ##
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    # Support both single GPU (int) and multi-GPU (list)
    gpu_config = configs["gpu"]
    if isinstance(gpu_config, list):
        # Multiple GPUs: Don't hide other GPUs, use physical IDs directly
        # NCCL environment variables for better multi-GPU stability
        os.environ["NCCL_DEBUG"] = "INFO"     # Enable debug output
        # Disable peer-to-peer, use host memory
        os.environ["NCCL_P2P_DISABLE"] = "1"
        os.environ["NCCL_IB_DISABLE"] = "1"   # Disable InfiniBand
        os.environ["NCCL_SHM_DISABLE"] = "1"  # Disable shared memory
        print("NCCL settings: P2P_DISABLE=1, IB_DISABLE=1, SHM_DISABLE=1, DEBUG=INFO")
        configs["use_multi_gpu"] = True
        # Use physical GPU IDs directly (no remapping)
        configs["gpu_ids"] = gpu_config
        print(f"Multi-GPU mode: Using physical GPU IDs {gpu_config}")
    else:
        # Single GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_config)
        configs["use_multi_gpu"] = False
        # Will be remapped to 0 after CUDA_VISIBLE_DEVICES
        configs["gpu_ids"] = [0]

    print('Cuda is available:', torch.cuda.is_available())
    print("visible devices: ", torch.cuda.device_count())
    if configs["use_multi_gpu"]:
        print(
            f"Using multi-GPU training on {len(configs['gpu_ids'])} GPUs (IDs: {configs['gpu_ids']})")

        # Test accessibility of specified GPUs only
        try:
            if torch.cuda.is_available():
                print(f"Testing accessibility of GPUs {configs['gpu_ids']}...")
                for gpu_id in configs['gpu_ids']:
                    with torch.cuda.device(gpu_id):
                        torch.cuda.empty_cache()
                        _ = torch.zeros(1).cuda()
                        del _
                print(
                    f"GPU accessibility test passed for GPUs {configs['gpu_ids']}")
        except Exception as e:
            print(f"\n{'='*70}")
            print(f"CRITICAL: GPU test failed for GPUs {configs['gpu_ids']}")
            print(f"Error: {e}")
            print(f"{'='*70}")
            print("\nThe specified GPUs have a persistent CUDA error.")
            print("Try different GPUs or single-GPU mode.")
            print(f"{'='*70}\n")
            raise RuntimeError(f"Cannot access GPUs {configs['gpu_ids']}") from e

    ## Set max CPU threads ##
    torch.set_num_threads(configs["threads"])

    return configs


def addTrainParams(configs):
    """
    Add training parameters to configs. If not specified, use default values.
    """
    model_class = MODELS_REGISTRY[configs["model"]]

    # Defaults
    configs["time"] = configs.get(
        "time", datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
    configs["dataset"] = configs.get("dataset")
    configs["notebookTemplate"] = configs.get(
        "notebookTemplate", configs["basePath"] + "templates/AE_template.ipynb")

    configs["trainConfigs"] = configs.get("trainConfigs", {})
    configs["trainConfigs"]["metrics"] = configs["trainConfigs"].get("metrics",  # Set default metrics for AE if model is a AE AND no metrics were specified
                                                                     ["reconstructionMetric", "samplingMetric",
                                                                         "smoothnessMetric", "checkpointSave"]
                                                                     if issubclass(model_class, torchAE)
                                                                     else ["samplingMetric", "checkpointSave"])

    # Parse metrics - support both string names and dict configs
    parsed_metrics = []
    for metric_config in configs["trainConfigs"]["metrics"]:
        if isinstance(metric_config, dict):
            # Dict format: {metricName: {param: value}} or {metricName: value}
            metric_name = list(metric_config.keys())[0]
            metric_params = metric_config[metric_name]
            if isinstance(metric_params, dict):
                parsed_metrics.append(
                    getattr(deepGenMetrics, metric_name)(**metric_params))
            else:
                # Shorthand: {checkpointSave: 5} means epochTrigger=5
                parsed_metrics.append(
                    getattr(deepGenMetrics, metric_name)(epochTrigger=metric_params))
        else:
            # String format: "metricName"
            parsed_metrics.append(getattr(deepGenMetrics, metric_config)())
    configs["trainConfigs"]["metrics"] = parsed_metrics

    configs["trainConfigs"]["teacher"] = configs["trainConfigs"].get(
        "teacher",    False)
    configs["trainConfigs"]["latAnneal"] = configs["trainConfigs"].get(
        "latAnneal",  True)
    configs["trainConfigs"]["learn_rate"] = configs["trainConfigs"].get(
        "learn_rate", 0.0003)
    configs["trainConfigs"]["epochs"] = configs["trainConfigs"].get(
        "epochs",     10)
    configs["trainConfigs"]["batchSize"] = configs["trainConfigs"].get(
        "batchSize",  512)
    configs["trainConfigs"]["pre_train"] = configs["trainConfigs"].get(
        "pre_train",  0)

    # Read CLI params
    parser = argparse.ArgumentParser()
    parser.add_argument('--time', type=str, nargs='?')
    parser.add_argument('--epochs', type=int, nargs='?')
    parser.add_argument('--metrics', type=str, nargs='?')
    parser.add_argument('--dataset', type=str, nargs='?')
    parser.add_argument('--teacher', type=str, nargs='?')
    parser.add_argument('--latAnneal', type=str, nargs='?')
    parser.add_argument('--batchSize', type=int, nargs='?')
    parser.add_argument('--pre_train', type=int, nargs='?')
    args, _ = parser.parse_known_args()

    time = args.time
    epochs = args.epochs
    metrics = args.metrics
    dataset = args.dataset
    teacher = args.teacher
    latAnneal = args.latAnneal
    batchSize = args.batchSize
    pre_train = args.pre_train

    # Override file params with CLI params
    if time is not None:
        configs["time"] = time
    if dataset is not None:
        configs["dataset"] = dataset
    if metrics is not None:
        configs["trainConfigs"]["metrics"] = [
            getattr(deepGenMetrics, metricName)() for metricName in metrics.split(",")]
    if teacher is not None:
        configs["trainConfigs"]["teacher"] = teacher
    if latAnneal is not None:
        configs["trainConfigs"]["latAnneal"] = latAnneal
    if epochs is not None:
        configs["trainConfigs"]["epochs"] = epochs
    if batchSize is not None:
        configs["trainConfigs"]["batchSize"] = batchSize
    if pre_train is not None:
        configs["trainConfigs"]["pre_train"] = pre_train

    print("\n")
    for key in configs.keys():
        print(" ", f"{key}:", "\t" if len(key) > 3 else "\t\t", configs[key])
    print("\n")

    # Need to refactor code to replace usage of this key with the "trainConfigs" one
    configs["batchSize"] = configs["trainConfigs"]["batchSize"]

    # Create descriptive results directory name with dataset, model, and notation
    dataset_name = configs.get("dataset", "unknown")
    if dataset_name and "/" in str(dataset_name):
        # If dataset is a path, extract just the filename
        dataset_name = dataset_name.split(
            "/")[-1].replace(".smiles", "").replace(".smi", "")

    results_folder_name = "{time}_{dataset}_{model}_{notation}".format(
        time=configs["time"],
        dataset=dataset_name or "nodata",
        model=configs["model"],
        # Remove "notation" suffix for cleaner name
        notation=configs["notation"].replace("notation", "")
    )

    configs["resultsDir"] = configs["basePath"] + \
        "results/{:s}/".format(results_folder_name)

    configs["modelPath"] = configs["resultsDir"] + \
        "{:s}_TORCH_{:s}.pt".format(configs["model"], configs["time"])

    configs["generatedDir"] = configs["resultsDir"] + "generated_molecules/"
    configs["generatedPath"] = configs["generatedDir"] + "{:s}_{:s}_gen_{:s}.smi".format(
        configs["notation"].strip("notation"), configs["model"], configs["time"])
    configs["genVALIDSPath"] = configs["generatedDir"] + "{:s}_{:s}_valid_{:s}.smi".format(
        configs["notation"].strip("notation"), configs["model"], configs["time"])

    # If explicit paths not provided, resolve from dataset name
    if "trainPath" not in configs or "validationPath" not in configs:
        configs["trainPath"], configs["validationPath"] = datasetPaths(
            configs["dataset"], configs["basePath"])

    return configs


def addTflParams(configs):

    # Defaults
    configs["sweetCLFpath"] = configs.get("sweetCLFpath", [
                                          "predictiveModels/modelSVM.sav", "predictiveModels/modelRF.sav", "predictiveModels/modelDNN.h5"])
    for i in range(len(configs["sweetCLFpath"])):
        configs["sweetCLFpath"][i] = configs["basePath"] + \
            configs["sweetCLFpath"][i]
    configs["notebookTemplate"] = configs.get(
        "notebookTemplate", configs["basePath"] + "templates/TfL_template.ipynb")
    configs["transferLearn"] = configs.get(
        "transferLearn", [["data/sweeteners_padded.smi", 20]])
    # Normalise entries — three accepted formats:
    #   compact dict:  - {path: ..., epochs: N}
    #   split dicts:   - path: ...\n  - epochs: N   (two consecutive entries)
    #   legacy list:   - [path, N]
    normalised = []
    entries = configs["transferLearn"]
    i = 0
    while i < len(entries):
        entry = entries[i]
        if isinstance(entry, dict):
            if "path" in entry and "epochs" in entry:
                normalised.append([entry["path"], int(entry["epochs"])])
                i += 1
            elif "path" in entry and i + 1 < len(entries) and isinstance(entries[i + 1], dict) and "epochs" in entries[i + 1]:
                normalised.append([entry["path"], int(entries[i + 1]["epochs"])])
                i += 2
            else:
                raise ValueError(f"Unrecognised transferLearn entry at index {i}: {entry}")
        else:
            normalised.append(list(entry))
            i += 1
    configs["transferLearn"] = normalised
    # Project root is 3 levels up from basePath (src/molevogen/deepmolgen/ → repo root)
    _project_root = os.path.abspath(os.path.join(configs["basePath"], "../../..")) + "/"
    for i in range(len(configs["transferLearn"])):
        raw = configs["transferLearn"][i][0]
        if os.path.isabs(raw):
            configs["transferLearn"][i][0] = raw
        elif os.path.isfile(configs["basePath"] + raw):
            configs["transferLearn"][i][0] = configs["basePath"] + raw
        else:
            # Fall back to project root (covers data/ paths relative to repo root)
            configs["transferLearn"][i][0] = _project_root + raw
    configs["trainConfigs"] = configs.get("trainConfigs", {})

    configs["trainConfigs"]["metrics"] = configs["trainConfigs"].get(
        "metrics", ["finetuneMetric", "checkpointSave"])

    # Parse metrics - support both string names and dict configs
    parsed_metrics = []
    for metric_config in configs["trainConfigs"]["metrics"]:
        if isinstance(metric_config, dict):
            metric_name = list(metric_config.keys())[0]
            metric_params = metric_config[metric_name]
            if isinstance(metric_params, dict):
                parsed_metrics.append(
                    getattr(deepGenMetrics, metric_name)(**metric_params))
            else:
                parsed_metrics.append(
                    getattr(deepGenMetrics, metric_name)(epochTrigger=metric_params))
        else:
            parsed_metrics.append(getattr(deepGenMetrics, metric_config)())
    configs["trainConfigs"]["metrics"] = parsed_metrics
    configs["trainConfigs"]["latAnneal"] = configs["trainConfigs"].get(
        "latAnneal",  False)
    configs["trainConfigs"]["teacher"] = configs["trainConfigs"].get(
        "teacher",    False)
    configs["trainConfigs"]["pre_train"] = configs["trainConfigs"].get(
        "pre_train",  0)

    # Read CLI params
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str)
    parser.add_argument('--metrics', type=str, nargs='?')
    parser.add_argument('--tfpaths', nargs='+')
    parser.add_argument('--tfepochs', nargs='+')
    parser.add_argument('--timetrained', type=str)
    args, _ = parser.parse_known_args()

    name = args.name
    metrics = args.metrics
    tfPaths = args.tfpaths
    tfEpochs = args.tfepochs
    timetrained = args.timetrained

    # Override file params with CLI params
    if "name" not in configs and name is None:
        raise ValueError("Must provide trained model path name")
    elif name is not None:
        configs["name"] = name

    if tfPaths is not None and tfEpochs is not None:
        configs["transferLearn"] = list(zip(tfPaths, tfEpochs))

    if "timetrained" not in configs and timetrained is None:
        raise ValueError("Must provide models time of training")
    elif timetrained is not None:
        configs["time"] = timetrained
    else:
        configs["time"] = configs["timetrained"]

    if metrics is not None:
        configs["metrics"] = [getattr(metrics, metricName)()
                              for metricName in metrics]

    # Find the pretrained model's results directory.
    # Training names folders {time}_{dataset}_{model}_{notation}/
    # so glob for any folder starting with the given timestamp.
    # Exclude TFL-derived directories (they contain '_tfl_' in the name).
    base_results = configs["basePath"] + "results/"
    candidates = [c for c in _glob.glob(base_results + configs["time"] + "*/")
                  if "_tfl_" not in os.path.basename(os.path.normpath(c))]
    if len(candidates) == 1:
        configs["pretrainedResultsDir"] = candidates[0]
    elif not candidates:
        configs["pretrainedResultsDir"] = base_results + configs["time"] + "/"
    else:
        raise ValueError(
            f"Multiple result directories match timestamp '{configs['time']}':\n"
            + "\n".join(candidates)
            + "\nProvide the full folder name as timetrained to disambiguate."
        )

    # Derive the pretrained model's tag from its folder name (e.g. "2026-03-27_11-04-12_guacamol_mosesVAE_SMILES")
    configs["pretrainedTag"] = os.path.basename(os.path.normpath(configs["pretrainedResultsDir"]))

    # Checkpoint files were saved using the bare timestamp (YYYY-MM-DD_HH-MM-SS)
    # regardless of the folder name suffix. Extract it from the full timetrained value.
    import re as _re
    _ts_match = _re.match(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', configs["time"])
    _checkpoint_time = _ts_match.group(1) if _ts_match else configs["time"]

    configs["epoch"] = int(configs["name"].split("_")[-1])
    epoch_subdir = "epoch_checkpoints/epoch_{:d}/".format(configs["epoch"])
    configs["modelPath"] = (
        configs["pretrainedResultsDir"] + epoch_subdir
        + "{:s}_TORCH_{:s}{:s}.pt".format(configs["model"], _checkpoint_time, configs["name"])
    )

    # --- Build a *separate* TFL results directory ---
    # Name: {pretrainedTag}_tfl_{tfl_timestamp}[_{tfl_dataset}]/
    import datetime as _dt
    configs["tflTime"] = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Derive a short TFL dataset label from the first transferLearn path
    _tfl_dataset = ""
    if configs["transferLearn"]:
        _tfl_dataset = os.path.basename(configs["transferLearn"][0][0])
        _tfl_dataset = _tfl_dataset.replace(".smi", "").replace(".smiles", "").replace(".csv", "")

    tfl_folder_name = "{pretrained}_tfl_{tfltime}_{tfldata}".format(
        pretrained=configs["pretrainedTag"],
        tfltime=configs["tflTime"],
        tfldata=_tfl_dataset or "nodata",
    )
    configs["resultsDir"] = base_results + tfl_folder_name + "/"

    configs["generatedDir"] = configs["resultsDir"] + "generated_molecules/"
    configs["generatedPath"] = configs["generatedDir"] + "{:s}_{:s}_gen_{:s}.smi".format(
        configs["notation"].strip("notation"), configs["model"], configs["tflTime"])
    configs["genVALIDSPath"] = configs["generatedDir"] + "{:s}_{:s}_valid_{:s}.smi".format(
        configs["notation"].strip("notation"), configs["model"], configs["tflTime"])

    print("\n")
    for key in configs.keys():
        print(" ", f"{key}:", "\t" if len(key) > 3 else "\t\t", configs[key])
    print("\n")

    return configs


def addSampleParams(configs):

    # Defaults
    configs["generatedQuantity"] = configs.get("generatedQuantity", 128)

    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str)
    parser.add_argument('--outfile', type=str)
    parser.add_argument('--quantity', type=int, nargs='?')
    parser.add_argument('--timetrained', type=str)
    args, _ = parser.parse_known_args()

    name = args.name
    outfile = args.outfile
    quantity = args.quantity
    timetrained = args.timetrained

    if quantity is not None:
        configs["generatedQuantity"] = quantity

    if "name" not in configs and name is None:
        raise ValueError("Must provide trained model path name")
    elif name is not None:
        configs["name"] = name

    if "timetrained" not in configs and timetrained is None:
        raise ValueError("Must provide models time of training")
    elif timetrained is not None:
        configs["time"] = timetrained
    else:
        configs["time"] = configs["timetrained"]

    configs["resultsDir"] = configs["basePath"] + \
        "results/{:s}/".format(configs["time"])
    configs["modelPath"] = configs["resultsDir"] + \
        "{:s}_TORCH_{:s}{:s}.pt".format(
            configs["model"], configs["time"], configs["name"])

    if "outfile" not in configs and outfile is None:
        raise ValueError("Must provide path to save molecules")
    elif outfile is not None:
        configs["outfile"] = outfile
    else:
        configs["generatedDir"] = configs["resultsDir"] + "generated_molecules/"
        configs["generatedPath"] = configs["generatedDir"] + "{:s}_{:s}_gen_{:s}.smi".format(
            configs["notation"].strip("notation"), configs["model"], configs["time"])
        configs["genVALIDSPath"] = configs["generatedDir"] + "{:s}_{:s}_valid_{:s}.smi".format(
            configs["notation"].strip("notation"), configs["model"], configs["time"])

    print("\n")
    for key in configs.keys():
        print(" ", f"{key}:", "\t" if len(key) > 3 else "\t\t", configs[key])
    print("\n")

    return configs
