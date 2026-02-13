import json
import os
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from Datasets.Datasets import NumpyDataset
from compoundFeaturization.rdkitFingerprints import RDKFingerprint
from compoundFeaturization.rdkitFingerprints import MorganFingerprint
from compoundFeaturization.rdkitFingerprints import AtomPairFingerprint
from rdkit.Chem import MolFromSmiles, Mol
from scalers.sklearnScalers import StandardScaler
from standardizer.CustomStandardizer import CustomStandardizer
from compoundFeaturization.rdkitDescriptors import TwoDimensionDescriptors

import numpy as np


def interface_to_run_ensemble(molecules, list_of_model_paths, models_folder_path, worst_fitness=0.0):
    rdk_fingerprints = None
    ecfp4_fingerprints = None
    ecfp8_fingerprints = None
    two_d = None
    atom_pair_fp = None

    dataset = NumpyDataset(molecules)

    standardisation_params = {
        'REMOVE_ISOTOPE': True,
        'NEUTRALISE_CHARGE': True,
        'REMOVE_STEREO': False,
        'KEEP_BIGGEST': True,
        'ADD_HYDROGEN': False,
        'KEKULIZE': True,
        'NEUTRALISE_CHARGE_LATE': True}

    CustomStandardizer(params=standardisation_params).standardize(dataset)

    all_predictions = []

    for i, model_path in enumerate(list_of_model_paths):
        model = joblib.load(model_path)

        if "rdk" in model_path:
            if rdk_fingerprints is None:
                fingerprints = RDKFingerprint()
                fingerprints.featurize(dataset)
                rdk_fingerprints = dataset.X
            else:
                dataset.X = rdk_fingerprints
            fs_config_file_path = os.path.join(models_folder_path, "rdk", "feature_selection_config.json")

        elif "ecfp8" in model_path:
            if ecfp8_fingerprints is None:
                fingerprints = MorganFingerprint(radius=4, chiral=True)
                fingerprints.featurize(dataset)
                ecfp8_fingerprints = dataset.X

            else:
                dataset.X = ecfp8_fingerprints

            fs_config_file_path = os.path.join(models_folder_path, "ecfp8", "feature_selection_config.json")

        elif "ecfp4" in model_path:
            if ecfp4_fingerprints is None:
                fingerprints = MorganFingerprint(chiral=True)
                fingerprints.featurize(dataset)
                ecfp4_fingerprints = dataset.X
            else:
                dataset.X = ecfp4_fingerprints

            fs_config_file_path = os.path.join(models_folder_path, "ecfp4", "feature_selection_config.json")

        elif "atompair" in model_path:
            if atom_pair_fp is None:
                fingerprints = AtomPairFingerprint(includeChirality=True)
                fingerprints.featurize(dataset)
                atom_pair_fp = dataset.X
            else:
                dataset.X = atom_pair_fp

            fs_config_file_path = os.path.join(models_folder_path, "atompair_fp", "feature_selection_config.json")

        elif "2d" in model_path:
            if two_d is None:
                two_d = TwoDimensionDescriptors()
                two_d.featurize(dataset)
                two_d = dataset.X
            else:
                dataset.X = two_d

            fs_config_file_path = os.path.join(models_folder_path, "2d", "feature_selection_config.json")

        if "2d" in model_path:
            columns_to_scale = [i for i in range(200)]
            scaler = StandardScaler()
            scaler.load_scaler(os.path.join(models_folder_path, "2d", "scaler"))
            scaler.transform(dataset, columns_to_scale)

        features_to_keep = get_features_to_keep(model_path, fs_config_file_path)

        dataset.select(features_to_keep, axis=1)

        predictions = model.predict(dataset)
        predictions = [i[1] for i in predictions]
        all_predictions.append(predictions)

    def mean_minus_variance(a):
        mean = np.mean(a)
        std = np.std(a)
        return mean - std

    final_all_predictions = np.empty(shape=len(dataset.ids))
    for prediction in all_predictions:
        final_all_predictions = np.column_stack((final_all_predictions, prediction))

    final_all_predictions = np.delete(final_all_predictions, 0, 1)
    mean_predictions = np.apply_along_axis(mean_minus_variance, 1, final_all_predictions)
    mean_predictions = np.round_(mean_predictions, decimals=2).tolist()

    ids = list(dataset.ids)

    final_results = np.full(len(molecules), worst_fitness)
    zip_iterator = zip(ids, mean_predictions)

    res_dict = dict(zip_iterator)
    print(res_dict)
    print(type(ids[0]), type(mean_predictions[0]))

    k = np.array(list(res_dict.keys()))
    v = np.array(list(res_dict.values()))
    final_results[k] = v
    final_results[final_results <= 0] = 0.00

    return final_results


def get_features_to_keep(model_path, fs_config_file_path):
    features_to_keep = None
    if "all" in model_path:
        features_to_keep = [i for i in range(2048)]


    elif "KbestFS" in model_path:
        f = open(fs_config_file_path, )

        data = json.load(f)

        features_to_keep = sorted(data["KbestFS"])

    elif "SelectFromModelFS" in model_path:
        f = open(fs_config_file_path, )

        data = json.load(f)

        features_to_keep = sorted(data["SelectFromModelFS"])

    return features_to_keep


def run_ensemble(molecules: List[str], worst_fitness=0.00) -> np.array:
    dir_path = Path().absolute()
    list_of_model_paths = [os.path.join(dir_path, "splitted_dataset/stratified_split/2d", "SelectFromModelFS_rf_model"),
                           os.path.join(dir_path, "splitted_dataset/stratified_split/ecfp8", "all_rf_model"),
                           os.path.join(dir_path, "splitted_dataset/stratified_split/rdk", "KbestFS_rf_model"),
                           os.path.join(dir_path, "splitted_dataset/stratified_split/rdk",
                                        "SelectFromModelFS_rf_model"),
                           os.path.join(dir_path, "splitted_dataset/stratified_split/atompair_fp", "KbestFS_rf_model")
                           ]

    models_folder_path = os.path.join(dir_path, "splitted_dataset/stratified_split/")

    predictions = interface_to_run_ensemble(molecules, list_of_model_paths, models_folder_path, worst_fitness=worst_fitness)

    return predictions


def test_run_ensemble():
    molecules = [
        "gsserdhserds",
        "C[C@@H]1[C@H]([C@@H]([C@H]([C@@H](O1)O[C@@H]2C[C@H]3[C@@](CC[C@H]([C@]3(C)CCC(=O)O)C(=C)C)([C@]4([C@H]2[C@H](CC4)[C@](C)(C/C=C/C(C)(C)O)O)C)C)O)O)O",
        "CC(=C)[C@@H]1CC[C@@]2([C@@H]([C@@]1(C)CCC(=O)O)C[C@H]([C@H]3[C@]2(CC[C@@H]3[C@](C)(C/C=C/C(C)(C)O)O)C)O[C@H]4[C@@H]([C@H]([C@H](CO4)O)O)O)C",
        "C[C@H]1[C@@H]([C@@H]([C@H]([C@@H](O1)O[C@H]2CC3C(C(CC4[C@@]3(CCC(C4(C)C)O[C@H]5[C@@H]([C@H]([C@@H](O5)COC(=O)C)O)O)C)C)[C@@]6(C2C(CC6)[C@@]7(CCC(O7)C(C)(C)O)C)C)O)O)O",
        "C[C@@H]1[C@H]([C@@H]([C@@H]([C@H](O1)O[C@H]2[C@H]([C@@]3(CC[C@@]4(C(=CC[C@H]5[C@]4(CC[C@@H]6[C@@]5(CC["
        "C@@H]([C@@]6(C)CO)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)C(=O)O)O)O)O[C@H]8[C@@H]([C@H]([C@@H](CO8)O)O)O)C)C)["
        "C@@H]3C[C@]2(C)CO)C)C)O)OC(=O)C)OC(=O)C)OC(=O)C",
        "C[C@@H]1CCC(O[C@@H]1O[C@H]2[C@@H]([C@@H]([C@H]([C@@H](O2)C)O)O)O)[C@@H](C)C3CC[C@@H]4[C@@]3(CC[C@H]5[C@H]4CC(=O)[C@@H]6[C@@]5(CC[C@@H](C6)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O[C@H]8[C@@H]([C@@H]([C@H]([C@@H](O8)C)O)O)O)C)C",
        "C[C@H]1CC[C@@H](O[C@@H]1O[C@H]2[C@@H]([C@@H]([C@H]([C@@H](O2)C)O)O)O)[C@@H](C)[C@H]3CC[C@H]4[C@@]3(CC[C@@H]5C4=CC(=O)[C@H]6[C@@]5(CC[C@H](C6)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O[C@H]8[C@@H]([C@@H]([C@H]([C@@H](O8)C)O)O)O)C)C",
        "C[C@@]12CCC[C@@]([C@H]1CC[C@]34[C@H]2CC[C@](C3)(C(=C)C4)O[C@H]5[C@@H]([C@H]([C@@H]([C@H](O5)CO)O)O)O[C@H]6[C@@H]([C@H]([C@@H]([C@H](O6)CO)O)O)O)(C)C(=O)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O"
    ]

    # molecules = [MolFromSmiles(mol) for mol in molecules]
    predictions = run_ensemble(molecules)
    print(predictions)
    assert len(predictions) == 8
    assert list(predictions) == [0.00, 0.37, 0.36, 0.45,
                                 0.03, 0.65, 0.57,
                                 0.86]


def test_with_wrong_molecules():
    dir_path = Path().absolute()
    test_set = os.path.join(dir_path, "splitted_dataset/stratified_split/rdk", "test_dataset.csv")
    valid_set = os.path.join(dir_path, "splitted_dataset/stratified_split/rdk", "valid_dataset.csv")
    test_set = pd.read_csv(test_set)
    valid_set = pd.read_csv(valid_set)
    molecules = list(test_set.mols)
    molecules.extend(list(valid_set.mols))
    print(len(molecules))
    #molecules = [MolFromSmiles(mol) for mol in molecules]
    print(len(molecules))
    predictions= run_ensemble(molecules)
    print(len(predictions))
    print(predictions)
    #assert len(mols) == 3509


def test_single_molecule():
    molecules = [
        "C[C@@H]1[C@H]([C@@H]([C@H]([C@@H](O1)O[C@@H]2C[C@H]3[C@@](CC[C@H]([C@]3(C)CCC(=O)O)C(=C)C)([C@]4([C@H]2[C@H](CC4)[C@](C)(C/C=C/C(C)(C)O)O)C)C)O)O)O"
    ]
    predictions = run_ensemble(molecules)
    print(predictions)
    assert len(predictions) == 1
    assert list(predictions) == [0.37]

def test_single_molecule_wrong():
    molecules = [
        "gsserdhserds"
    ]
    predictions = run_ensemble(molecules)
    print(predictions)
    assert len(predictions) == 1
    assert list(predictions) == [0.37]



if __name__=="__main__":
    #test_run_ensemble()
    test_with_wrong_molecules()
    #test_single_molecule()
    #test_single_molecule_wrong()
