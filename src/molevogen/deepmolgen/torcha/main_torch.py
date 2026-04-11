import glob as _glob
import os
import sys
from pathlib import Path
import shutil
import subprocess


from ..representations import smUtils
from .. import metrics
from .. import parameters

from .models import MODELS_REGISTRY

from molevogen.deepmolgen.representations import NOTATIONS_REGISTRY


def initialize_notation(configs, listSMILES):
    """
    Initialize notation class based on configuration.
    Handles SMILES (with different tokenization methods) and SELFIES.

    Args:
        configs: Configuration dictionary
        listSMILES: Combined list of SMILES strings for vocabulary building

    Returns:
        notation: Initialized notation object
    """
    notation_class = get_notation_class(configs["notation"])
    tokenization = configs.get("tokenization", {})
    tokenization_method = tokenization.get("method", "fixed_vocab")

    # Handle SELFIES separately - it always builds vocab from training data when provided
    if configs["notation"] == "SELFIESnotation":
        if tokenization_method != "fixed_vocab":
            print(f"Warning: tokenization method '{tokenization_method}' is ignored for SELFIES. "
                  "SELFIES always uses its own bracket-level tokenizer.")
        return notation_class(listSMILESTrain=listSMILES)

    # Build vocabulary from both train and eval data to ensure all tokens are covered
    if tokenization_method in ("char_level", "atomwise"):
        merge_halogens = tokenization.get("merge_halogens", False)
        return notation_class(
            listSMILES=listSMILES,
            tokenization_method=tokenization_method,
            merge_halogens=merge_halogens
        )
    elif tokenization_method == "smilespe":
        return notation_class(
            listSMILES=listSMILES,
            tokenization_method=tokenization_method,
            smilespe_vocab_path=None  # Not used but kept for API compatibility
        )
    else:  # fixed_vocab
        return notation_class(
            tokenization_method=tokenization_method
        )


def loadDataset(configs, notation=None):
    """
    Load and preprocess dataset for training.
    Supports flexible tokenization and preprocessing options.

    Args:
        configs: Configuration dictionary.
        notation: Optional notation object. When provided (e.g. during
            transfer learning), its vocabulary and tokenization method are
            reused instead of building a new notation from the data.
    """
    trainPath = configs["trainPath"]
    evalPath = configs["validationPath"]

    listSMILEStrain = smUtils.readSmilesFile(trainPath)
    listSMILESeval = smUtils.readSmilesFile(evalPath)

    # Preprocess SMILES if configured
    listSMILEStrain, listSMILESeval = smUtils.preprocess_dataset(
        listSMILEStrain, listSMILESeval, configs)

    # Initialize notation with combined vocabulary (unless one was provided)
    if notation is None:
        listALLSMILES = listSMILEStrain + listSMILESeval
        notation = initialize_notation(configs, listALLSMILES)

    # Convert to internal representation
    listMOLStrain = notation.fromSMILES(listSMILEStrain)
    listMOLSeval = notation.fromSMILES(listSMILESeval)

    lenOfMols = len(max(notation.toIntList(listMOLStrain), key=len))

    # Save processed training data for analysis
    import pickle
    output_path = configs["resultsDir"] + 'train_smiles_post.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(listMOLStrain, f)

    return notation, lenOfMols, listMOLStrain, listMOLSeval


def getData(model, listMOLStrain, listMOLSeval):

    X_train = model.inputPrep(listMOLStrain)
    Y_train = model.targetPrep(listMOLStrain)
    X_eval = model.inputPrep(listMOLSeval)
    Y_eval = model.targetPrep(listMOLSeval)

    return X_train, Y_train, X_eval, Y_eval, listMOLSeval


def transfLearn(model, configs):

    configs["modelFinedPath"] = []
    configs["generFinedPath"] = []

    # Base path for fine-tuned models in the TFL results directory
    _tfl_model_base = configs["resultsDir"] + "{:s}_TORCH_{:s}".format(
        configs["model"], configs.get("tflTime", configs["time"]))

    ## Transfer Learning ##
    dicFineTune = []

    for i, (finePath, epochs) in enumerate(configs["transferLearn"]):

        configs["trainPath"] = finePath
        configs["validationPath"] = finePath

        configs["generatedPath"] = configs["generatedPath"].split(
            ".")[0] + "_fine{:s}.smi".format(str(i))
        configs["genVALIDSPath"] = configs["generatedPath"].split(
            ".")[0] + "_fine_valid{:s}.smi".format(str(i))

        configs["modelFinedPath"].append(
            _tfl_model_base + "_fine{:s}.pt".format(str(i)))
        configs["generFinedPath"].append(
            (configs["generatedPath"], configs["genVALIDSPath"]))
        model.config["modelPath"] = configs["modelFinedPath"][-1]

        ## Data ##
        # Use the model's notation so TFL data is tokenised with the same
        # vocabulary & method the model was pre-trained with.
        _, _, listMOLStrain, listMOLSeval = loadDataset(
            configs, notation=model.notation)

        # Filter molecules whose token length exceeds the model's trained sequence length.
        # The GRU BPTT reserve scales with seq_len; using much longer sequences than the
        # model was trained on causes OOM and poor reconstruction quality anyway.
        max_model_len = getattr(model, "strLength", None)
        if max_model_len and max_model_len > 0:
            n_before = len(listMOLStrain)
            listMOLStrain = [m for m in listMOLStrain if len(m) <= max_model_len]
            listMOLSeval  = [m for m in listMOLSeval  if len(m) <= max_model_len]
            if len(listMOLStrain) < n_before:
                print(f"\tSeq-length filter: kept {len(listMOLStrain)}/{n_before} "
                      f"training molecules (max_model_len={max_model_len})")

        X_train, Y_train, X_eval, Y_eval, listSMILESeval = getData(
            model, listMOLStrain, listMOLSeval)

        # Store training molecules on model so metrics (e.g. t-SNE) can access them
        model.listMOLStrain = listMOLStrain

        ## Adjust training parameters ##
        # Use config learn_rate if explicitly set, otherwise apply a decaying schedule
        # (starts at 0.0005 for i=0, decreases by 0.0001 per stage, floor 0.0002)
        config_lr = configs["trainConfigs"].get("learn_rate")
        if config_lr is not None:
            learn_rate = config_lr
        else:
            learn_rate = 0.0006-(0.0001*(i+1)) if 0.0006 - \
                (0.0001*(i+1)) > 0.0002 else 0.0002

        # Determine effective batch size:
        # Priority: explicit TFL config > dataset-size heuristic > checkpoint default
        tfl_batch = configs["trainConfigs"].get("batchSize")
        batchSize = tfl_batch if tfl_batch is not None else model.batchSize
        if len(X_train) < 5000:
            batchSize = min(batchSize, 64)
            if len(X_train) < 2048:
                batchSize = min(batchSize, 32)
        model.batchSize = batchSize
        model.modelEncoder.batchSize = batchSize
        model.modelDecoder.batchSize = batchSize

        model.config["trainConfigs"]["learn_rate"] = learn_rate
        model.config["trainConfigs"]["epochs"] = epochs
        model.config["trainConfigs"]["batchSize"] = batchSize
        model.config["batchSize"] = batchSize

        ## Train ##
        dicFineTune.append(model.train(
            X_train, Y_train, X_eval=X_eval, Y_eval=Y_eval, SMILES_eval=listSMILESeval))

        ## Save Model ##
        model.saveModel(configs["modelFinedPath"][-1])

        ## Generate Molecules ##
        _, mosesReport = evalModel(model, configs, mosesFlag=False)

    # Point model config at the last fine-tuned checkpoint
    model.config["modelPath"] = configs["modelFinedPath"][-1] if configs["modelFinedPath"] else configs["modelPath"]

    return dicFineTune, mosesReport


def newTrain(configs):
    batchSize = configs["batchSize"]
    evalPath = configs["validationPath"]

    listSMILESeval = smUtils.readSmilesFile(evalPath)

    ## Create Model ##
    notation, lenOfMols, listMOLStrain, listMOLSeval = loadDataset(configs)

    modelConfigs = [batchSize, notation, lenOfMols]
    smUtils.saveObj(modelConfigs, configs["resultsDir"]+"modelConfigs")

    model_class = get_model_class(configs["model"])

    mModel = model_class(batchSize=batchSize,
                         notation=notation,
                         strLength=lenOfMols,
                         configs=configs)

    mModel.createModel()

    ## Data ##
    X_train, Y_train, X_eval, Y_eval, listSMILESeval = getData(
        mModel, listMOLStrain, listMOLSeval)

    # PASS TRAINING DATA TO MODEL FOR METRICS
    mModel.listMOLStrain = listMOLStrain  # Store full training set in model
    mModel.listSMILEStrain = smUtils.readSmilesFile(
        configs["trainPath"])  # Store original SMILES too

    ## Train ##
    dicTrain, dicEvals = mModel.train(
        X_train, Y_train, X_eval=X_eval, Y_eval=Y_eval, SMILES_eval=listSMILESeval)

    return mModel, dicTrain, dicEvals


def evalModel(torchModel, configs, mosesFlag=True):

    trainPath = configs["trainPath"]
    evalPath = configs["validationPath"]
    generatedPath = configs["generatedPath"]
    genVALIDSPath = configs["genVALIDSPath"]

    torchModel.generateMols(1024, outFile=generatedPath)

    generatedMetrics = metrics.validityANDCopies(
        generatedPath, genVALIDSPath, torchModel.notation,
        activeFile=trainPath, intra=False)

    if mosesFlag:
        try:
            import moses
            mosesReport = moses.get_all_metrics(gen=smUtils.readSmilesFile(
                generatedPath), test=smUtils.unpadSMILES(smUtils.readSmilesFile(evalPath)))
        except (ImportError, ZeroDivisionError, ModuleNotFoundError, AttributeError) as e:
            print(f"MOSES metrics unavailable: {e}")
            mosesReport = {}
    else:
        mosesReport = {}

    return generatedMetrics, mosesReport


def _sanitize_and_save_results(results, results_dir):
    """Save results pickle, replacing unpicklable metric objects with strings.

    Returns the path to the saved .pkl file.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    results_safe = dict(results)
    if "configs" in results_safe:
        _cfg = dict(results_safe["configs"])
        if "trainConfigs" in _cfg:
            _tc = dict(_cfg["trainConfigs"])
            if "metrics" in _tc:
                _tc["metrics"] = [str(m) for m in _tc["metrics"]]
            _cfg["trainConfigs"] = _tc
        results_safe["configs"] = _cfg

    pkl_path = str(results_dir / "curResults")
    smUtils.saveObj(results_safe, pkl_path)
    print(f"\tResults saved → {pkl_path}.pkl")
    return pkl_path + ".pkl"


def executeNotebook(results, configs):
    results_dir = Path(configs["resultsDir"])

    # Use tflTime for TFL runs, otherwise fall back to time (training runs)
    hourDate = configs.get("tflTime", configs["time"])

    # Backwards-compatibility: if an old unsuffixed results folder exists
    # (e.g. results/{time}/) and the new suffixed folder does not, rename it
    # to include model and notation name. This preserves previous outputs.
    # (Only relevant for training runs, not TFL which creates its own dir.)
    if "tflTime" not in configs:
        base_results_plain = Path(
            configs["basePath"]) / "results" / configs["time"]
        if base_results_plain.exists() and not results_dir.exists():
            try:
                base_results_plain.rename(results_dir)
            except OSError:
                results_dir.mkdir(parents=True, exist_ok=True)
        else:
            results_dir.mkdir(parents=True, exist_ok=True)
    else:
        results_dir.mkdir(parents=True, exist_ok=True)

    in_file = Path(configs["notebookTemplate"])
    cp_file = results_dir / in_file.name
    model_name = configs.get('model', 'unknown')
    notation_name = configs.get('notation', 'unknown')

    # copy the notebook template into the results dir
    shutil.copy2(in_file, cp_file)

    # Save results pickle (if not already saved by caller)
    src_pkl = results_dir / "curResults.pkl"
    if not src_pkl.exists():
        _sanitize_and_save_results(results, results_dir)

    # execute the notebook using the current interpreter/env
    # nbconvert adds .html
    out_stem = f"_report_{model_name}_{notation_name}_{hourDate}"
    cmd = [
        sys.executable, "-m", "nbconvert",
        "--to", "html",
        "--execute",
        "--ExecutePreprocessor.timeout=-1",
        "--output", out_stem,
        "--output-dir", str(results_dir),
        "--log-level", "INFO",  # Show progress but suppress warnings like missing alt text
        str(cp_file),
    ]
    subprocess.run(cmd, check=True)

    # clean up / finalize artifacts
    dst_pkl = results_dir / f"results_{hourDate}.pkl"
    if src_pkl.exists():
        shutil.move(str(src_pkl), str(dst_pkl))

    # remove the copied template
    try:
        cp_file.unlink()
    except FileNotFoundError:
        pass

    # optional: return path to generated report
    return str(results_dir / f"{out_stem}.html")


def mainTrain(configs):
    print("\n=== Starting mainTrain ===")
    configs = parameters.addTrainParams(configs)
    smUtils.setSeed()

    # make a new directory to hold the results
    os.makedirs(configs["resultsDir"], exist_ok=True)
    os.makedirs(configs["generatedDir"], exist_ok=True)

    ## Train new model ##
    mModel, dicTrain, dicEvals = newTrain(configs)

    ## Eval model ##
    generatedMetrics, mosesReport = evalModel(mModel, configs, mosesFlag=False)

    ## Produce training report ##
    results = {"dicTrain": dicTrain, "dicEvals": dicEvals,
               "generatedMetrics": generatedMetrics, "mosesReport": mosesReport, "configs": configs}

    # Save results immediately so they survive notebook-generation failures.
    _sanitize_and_save_results(results, configs["resultsDir"])

    try:
        executeNotebook(results, configs)
    except Exception as e:
        print(f"\n⚠ Notebook generation failed: {e}")
        print(f"  Results are saved in: {configs['resultsDir']}curResults.pkl")
        print(f"  Re-generate with: python -m molevogen.deepmolgen.torcha.main_torch "
              f"--results-dir '{configs['resultsDir']}'")


def mainTFL(configs):
    configs = parameters.addTflParams(configs)
    smUtils.setSeed()

    # --- Create the TFL results directory ---
    os.makedirs(configs["resultsDir"], exist_ok=True)
    os.makedirs(configs["generatedDir"], exist_ok=True)

    pretrained_dir = configs["pretrainedResultsDir"]

    ## Load prior training results ##
    # Try multiple naming conventions (current: curResults.pkl; legacy: results_{time}.pkl)
    _results_candidates = [
        pretrained_dir + "curResults.pkl",
        pretrained_dir + "results_" + configs["time"] + ".pkl",
    ] + _glob.glob(pretrained_dir + "results_*.pkl")
    results = None
    for _cand in _results_candidates:
        if os.path.isfile(_cand):
            results = smUtils.loadObj(_cand)
            break
    if results is None:
        raise FileNotFoundError(
            f"Could not find prior training results in '{pretrained_dir}'. "
            "Tried: curResults.pkl and results_*.pkl. "
            "Ensure the training run completed and saved its results."
        )
    configs["dataset"] = results["configs"]["dataset"]

    ## Load the model ##
    modelConfigs = smUtils.loadObj(pretrained_dir + "modelConfigs.pkl")

    model_class = get_model_class(configs["model"])
    mModel = model_class(
        batchSize=modelConfigs[0],
        notation=modelConfigs[1],
        strLength=modelConfigs[2],
        configs=configs)

    mModel.createModel(modelDir=configs["modelPath"])
    assert mModel.notation.charToInt == modelConfigs[
        1].charToInt, "Vocabulary mismatch after loading checkpoint!"

    # --- Save pretrained artifacts into TFL directory for reproducibility ---
    # 1. Copy the pretrained checkpoint used
    _checkpoint_dst = configs["resultsDir"] + "pretrained_checkpoint/"
    os.makedirs(_checkpoint_dst, exist_ok=True)
    _checkpoint_src = configs["modelPath"]
    # modelPath points to one .pt file; copy all encoder/decoder variants in the same dir
    _checkpoint_dir = os.path.dirname(_checkpoint_src)
    for _f in os.listdir(_checkpoint_dir):
        if _f.endswith(".pt"):
            shutil.copy2(
                os.path.join(_checkpoint_dir, _f),
                os.path.join(_checkpoint_dst, _f),
            )
    # 2. Copy the pretrained modelConfigs and results pickle
    shutil.copy2(pretrained_dir + "modelConfigs.pkl",
                 configs["resultsDir"] + "modelConfigs.pkl")
    for _cand in _results_candidates:
        if os.path.isfile(_cand):
            shutil.copy2(_cand, configs["resultsDir"] + "pretrained_results.pkl")
            break
    # 3. Save a manifest linking back to the pretrained run
    _manifest = {
        "pretrainedResultsDir": pretrained_dir,
        "pretrainedTag": configs["pretrainedTag"],
        "pretrainedCheckpoint": configs["modelPath"],
        "pretrainedEpoch": configs["epoch"],
        "tflTime": configs["tflTime"],
        "tflConfig": {k: v for k, v in configs.items()
                      if not callable(v) and k != "trainConfigs"},
    }
    smUtils.saveObj(_manifest, configs["resultsDir"] + "pretrained_manifest")
    # 4. Copy the TFL config file used to launch this run
    _config_path = configs.get("_configPath")
    if _config_path and os.path.isfile(_config_path):
        shutil.copy2(_config_path, configs["resultsDir"] + "tfl_config" + os.path.splitext(_config_path)[1])

    # Transfer Learning
    results["dicFineTune"], results["fineTuneMoses"] = transfLearn(
        mModel, configs)

    # Restore original training paths from saved config
    original_configs = results["configs"]
    configs["trainPath"] = original_configs.get("trainPath", configs.get("trainPath", ""))
    configs["validationPath"] = original_configs.get("validationPath", configs.get("validationPath", ""))
    results["configs"] = configs

    # Save results immediately so they survive notebook-generation failures.
    _sanitize_and_save_results(results, configs["resultsDir"])

    ## Produce tfl report ##
    try:
        executeNotebook(results, configs)
    except Exception as e:
        print(f"\n⚠ Notebook generation failed: {e}")
        print(f"  Results are saved in: {configs['resultsDir']}curResults.pkl")
        print(f"  Re-generate with: python -m molevogen.deepmolgen.torcha.main_torch "
              f"--results-dir '{configs['resultsDir']}'")


def mainSample(configs):
    configs = parameters.addSampleParams(configs)
    smUtils.setSeed()

    ## Load the model ##
    modelConfigs = smUtils.loadObj(configs["resultsDir"] + "modelConfigs.pkl")

    model_class = get_model_class(configs["model"])
    mModel = model_class(
        batchSize=modelConfigs[0],
        notation=modelConfigs[1],
        strLength=modelConfigs[2],
        configs=configs)

    mModel.createModel(modelDir=configs["modelPath"])
    assert mModel.notation.charToInt == modelConfigs[
        1].charToInt, "Vocabulary mismatch after loading checkpoint!"

    # Ensure the generated molecules subdirectory exists
    if "generatedDir" in configs:
        os.makedirs(configs["generatedDir"], exist_ok=True)

    ## Sample the model ##
    mModel.generateMols(configs["generatedQuantity"],
                        outFile=configs["generatedPath"])
    generatedMetrics = metrics.validityANDCopies(
        configs["generatedPath"], configs["genVALIDSPath"], modelConfigs[1])

    print(generatedMetrics)


def get_model_class(model_name):

    try:
        return MODELS_REGISTRY[model_name]
    except KeyError as exc:
        raise ValueError(
            f"Model '{model_name}' not found in registry. "
            f"Available models: {list(MODELS_REGISTRY.keys())}"
        ) from exc


def get_notation_class(notation_name):
    try:
        return NOTATIONS_REGISTRY[notation_name]
    except KeyError as exc:
        raise ValueError(
            f"Notation '{notation_name}' not found in registry. "
            f"Available notations: {list(NOTATIONS_REGISTRY.keys())}"
        ) from exc


def mainGenerateNotebook(results_dir):
    """Regenerate an HTML report from a previously saved results pickle.

    Looks for curResults.pkl first, then falls back to results_*.pkl.

    Usage:
        python -m molevogen.deepmolgen.torcha.main_torch --results-dir /path/to/results/
    """
    results_dir = Path(results_dir)
    candidates = [results_dir / "curResults.pkl"] + sorted(results_dir.glob("results_*.pkl"))
    pkl_path = None
    for c in candidates:
        if c.exists():
            pkl_path = c
            break
    if pkl_path is None:
        raise FileNotFoundError(
            f"No results pickle found in {results_dir}. "
            "Expected curResults.pkl or results_*.pkl")

    print(f"Loading results from {pkl_path}")
    results = smUtils.loadObj(str(pkl_path))
    configs = results["configs"]
    # Ensure resultsDir points to the directory we loaded from
    configs["resultsDir"] = str(results_dir) + ("" if str(results_dir).endswith("/") else "/")

    executeNotebook(results, configs)
    print(f"Notebook generated in {configs['resultsDir']}")


if __name__ == "__main__":
    import argparse as _argparse

    _pre = _argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--results-dir", type=str, default=None,
                       help="Path to a results directory containing curResults.pkl. "
                            "If given, regenerates the HTML report without retraining.")
    _pre_args, _ = _pre.parse_known_args()

    if _pre_args.results_dir:
        mainGenerateNotebook(_pre_args.results_dir)
    else:
        configs = parameters.getBaseParams()
        globals()[configs["task"]](configs)
