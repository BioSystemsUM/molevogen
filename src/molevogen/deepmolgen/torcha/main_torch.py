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
        return notation_class(listSMILESTrain=listSMILES)

    # Build vocabulary from both train and eval data to ensure all tokens are covered
    if tokenization_method == "char_level":
        return notation_class(
            listSMILES=listSMILES,
            tokenization_method=tokenization_method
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


def loadDataset(configs):
    """
    Load and preprocess dataset for training.
    Supports flexible tokenization and preprocessing options.
    """
    trainPath = configs["trainPath"]
    evalPath = configs["validationPath"]

    listSMILEStrain = smUtils.readSmilesFile(trainPath)
    listSMILESeval = smUtils.readSmilesFile(evalPath)

    # Preprocess SMILES if configured
    listSMILEStrain, listSMILESeval = smUtils.preprocess_dataset(
        listSMILEStrain, listSMILESeval, configs)

    # Initialize notation with combined vocabulary
    listALLSMILES = listSMILEStrain + listSMILESeval
    notation = initialize_notation(configs, listALLSMILES)

    # Convert SMILES to internal representation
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

    ## Transfer Learning ##
    dicFineTune = []

    for i, (finePath, epochs) in enumerate(configs["transferLearn"]):

        configs["trainPath"] = finePath
        configs["validationPath"] = finePath

        configs["generatedPath"] = configs["generatedPath"].split(
            ".")[0] + "_fine{:s}.smi".format(str(i))
        configs["genVALIDSPath"] = configs["generatedPath"].split(
            ".")[0] + "_fine_valid{:s}.smi".format(str(i))

        configs["modelFinedPath"].append(configs["modelPath"].split(".")[
                                         0] + "_fine{:s}.pt".format(str(i)))
        configs["generFinedPath"].append(
            (configs["generatedPath"], configs["genVALIDSPath"]))
        model.config["modelPath"] = configs["modelFinedPath"][-1]

        ## Data ##
        _, _, listMOLStrain, listMOLSeval = loadDataset(configs)
        X_train, Y_train, X_eval, Y_eval, listSMILESeval = getData(
            model, listMOLStrain, listMOLSeval)

        ## Adjst training parameters ##
        learn_rate = 0.0006-(0.0001*(i+1)) if 0.0006 - \
            (0.0001*(i+1)) > 0.0002 else 0.0002

        batchSize = model.batchSize
        if len(X_train) < 5000:
            batchSize = 64
            if len(X_train) < 2048:
                batchSize = 32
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

    model.config["modelPath"] = configs["modelPath"]

    return dicFineTune, mosesReport


def newTrain(configs):
    print("\n=== DEBUG: Starting newTrain ===")

    batchSize = configs["batchSize"]
    evalPath = configs["validationPath"]

    listSMILESeval = smUtils.readSmilesFile(evalPath)
    print(f"DEBUG: Loaded {len(listSMILESeval)} eval SMILES")

    ## Create Model ##
    print("DEBUG: Loading dataset...")
    notation, lenOfMols, listMOLStrain, listMOLSeval = loadDataset(configs)
    print(
        f"DEBUG: Dataset loaded - {len(listMOLStrain)} train, {len(listMOLSeval)} eval molecules")
    print(f"DEBUG: Max molecule length: {lenOfMols}")

    modelConfigs = [batchSize, notation, lenOfMols]
    smUtils.saveObj(modelConfigs, configs["resultsDir"]+"modelConfigs")

    model_class = get_model_class(configs["model"])
    print(f"DEBUG: get_model_class returned: {model_class}")
    print(f"DEBUG: Model class __name__: {model_class.__name__}")
    print(f"DEBUG: Model class __module__: {model_class.__module__}")
    print(f"DEBUG: Model class type: {type(model_class)}")
    try:
        print("DEBUG model in configs:", configs.get("model"))
    except Exception as e:
        print("DEBUG model in configs:", configs.get("model"))
        print("DEBUG model passed to createModel:", model_name)
        print("DEBUG created model class:", mModel.__class__.__name__)
    print(
        f"DEBUG: Is it mosesVAE from registry? {model_class is MODELS_REGISTRY['mosesVAE']}")
    print(
        f"DEBUG: Available models in registry: {list(MODELS_REGISTRY.keys())}")
    print(f"DEBUG: Requested model: '{configs['model']}'")

    # Check what's actually in the registry for mosesVAE
    actual_mosesVAE = MODELS_REGISTRY['mosesVAE']
    print(f"DEBUG: Registry mosesVAE class: {actual_mosesVAE}")
    print(f"DEBUG: Registry mosesVAE __name__: {actual_mosesVAE.__name__}")
    print(f"DEBUG: Are they the same object? {model_class is actual_mosesVAE}")

    print(f"DEBUG: Requested model: '{configs['model']}'")

    mModel = model_class(batchSize=batchSize,
                         notation=notation,
                         strLength=lenOfMols,
                         configs=configs)

    print("DEBUG: Calling createModel()...")
    mModel.createModel()
    print("DEBUG: Model created successfully")

    ## Data ##
    print("DEBUG: Preparing training data...")
    X_train, Y_train, X_eval, Y_eval, listSMILESeval = getData(
        mModel, listMOLStrain, listMOLSeval)

    # Handle both tensor and list formats
    x_train_info = f"shape {X_train.shape}" if hasattr(
        X_train, 'shape') else f"list of {len(X_train)} items"
    y_train_info = f"shape {Y_train.shape}" if hasattr(
        Y_train, 'shape') else f"list of {len(Y_train)} items"
    x_eval_info = f"shape {X_eval.shape}" if hasattr(
        X_eval, 'shape') else f"list of {len(X_eval)} items"
    y_eval_info = f"shape {Y_eval.shape}" if hasattr(
        Y_eval, 'shape') else f"list of {len(Y_eval)} items"

    print(f"DEBUG: X_train: {x_train_info}, Y_train: {y_train_info}")
    print(f"DEBUG: X_eval: {x_eval_info}, Y_eval: {y_eval_info}")

    # Check what type of data we have
    if isinstance(X_train, list) and len(X_train) > 0:
        print(
            f"DEBUG: X_train[0] type: {type(X_train[0])}, sample: {X_train[0][:50] if hasattr(X_train[0], '__getitem__') else X_train[0]}")

    # PASS TRAINING DATA TO MODEL FOR METRICS
    mModel.listMOLStrain = listMOLStrain  # Store full training set in model
    mModel.listSMILEStrain = smUtils.readSmilesFile(
        configs["trainPath"])  # Store original SMILES too

    ## Train ##
    print(
        f"DEBUG: Starting training for {configs['trainConfigs']['epochs']} epochs...")
    print(f"DEBUG: Batch size: {batchSize}")
    try:
        dicTrain, dicEvals = mModel.train(
            X_train, Y_train, X_eval=X_eval, Y_eval=Y_eval, SMILES_eval=listSMILESeval)
        print("DEBUG: Training completed successfully")
        print(
            f"DEBUG: dicTrain keys: {list(dicTrain.keys()) if isinstance(dicTrain, dict) else type(dicTrain)}")
        print(
            f"DEBUG: dicEvals keys: {list(dicEvals.keys())[:5] if isinstance(dicEvals, dict) else type(dicEvals)}...")
    except Exception as e:
        print(f"ERROR: Training failed with exception: {e}")
        import traceback
        traceback.print_exc()
        raise

    print("=== DEBUG: newTrain completed ===\n")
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


def executeNotebook(results, configs):
    results_dir = Path(configs["resultsDir"])

    # Backwards-compatibility: if an old unsuffixed results folder exists
    # (e.g. results/{time}/) and the new suffixed folder does not, rename it
    # to include model and notation name. This preserves previous outputs.
    base_results_plain = Path(
        configs["basePath"]) / "results" / configs["time"]
    if base_results_plain.exists() and not results_dir.exists():
        try:
            base_results_plain.rename(results_dir)
        except OSError:
            # best-effort: fall back to creating desired folder
            results_dir.mkdir(parents=True, exist_ok=True)
    else:
        results_dir.mkdir(parents=True, exist_ok=True)

    in_file = Path(configs["notebookTemplate"])
    cp_file = results_dir / in_file.name
    hourDate = configs["time"]
    model_name = configs.get('model', 'unknown')
    notation_name = configs.get('notation', 'unknown')

    # copy the notebook template into the results dir
    shutil.copy2(in_file, cp_file)

    # save the results in a pickle (smUtils will append .pkl)
    smUtils.saveObj(results, str(results_dir / "curResults"))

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
    src_pkl = results_dir / "curResults.pkl"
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
    os.system('mkdir ' + configs["resultsDir"])

    ## Train new model ##
    print("DEBUG: Calling newTrain...")
    mModel, dicTrain, dicEvals = newTrain(configs)
    print("DEBUG: newTrain returned")

    ## Eval model ##
    print("DEBUG: Evaluating model...")
    generatedMetrics, mosesReport = evalModel(mModel, configs, mosesFlag=False)
    print("DEBUG: Evaluation completed")

    ## Produce training report ##
    print("DEBUG: Generating report notebook...")
    results = {"dicTrain": dicTrain, "dicEvals": dicEvals,
               "generatedMetrics": generatedMetrics, "mosesReport": mosesReport, "configs": configs}
    executeNotebook(results, configs)
    print("=== mainTrain completed ===\n")


def mainTFL(configs):
    configs = parameters.addTflParams(configs)
    smUtils.setSeed()

    ## Load prior training results ##
    results = smUtils.loadObj(
        configs["resultsDir"] + "results_" + configs["time"] + ".pkl")
    configs["dataset"] = results["configs"]["dataset"]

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

    # Transfer Learning
    results["dicFineTune"], results["fineTuneMoses"] = transfLearn(
        mModel, configs)

    # Restore original train path
    configs["trainPath"], configs["validationPath"] = parameters.datasetPaths(
        configs["dataset"], configs["basePath"])
    results["configs"] = configs

    ## Produce tfl report ##
    executeNotebook(results, configs)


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


if __name__ == "__main__":

    configs = parameters.getBaseParams()

    globals()[configs["task"]](configs)
