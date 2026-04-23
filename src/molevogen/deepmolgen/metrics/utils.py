from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
from rdkit import Chem, rdBase

from ..representations import smUtils
from molevogen.deepmolgen.representations.selfies_notation import SELFIESnotation

rdBase.DisableLog('rdApp.error')


def validityANDCopies(generatedFile, validFile, notation, activeFile="", intra=True):
    """
    Perform a analysis of generated SMILES, determining validity, duplicates and direct copies from
    actives set (only if intra is false).
        generatedFile:  file containing generated SMILES, 1 per line
        validFile: file to write SMILES determined to be valid. Its contents will be overwritten
        activeFile: file containing active SMILES, 1 per line
        intra: whether to evaluate direct copies from actives set
    """
    generatedMOLS = smUtils.readSmilesFile(generatedFile)
    generatedSMILES = notation.toSMILES(generatedMOLS)
    if not intra and activeFile != "":
        trainSMILES = smUtils.readSmilesFile(activeFile)
    else:
        trainSMILES = []

    report, results = validityDiversity(
        generatedSMILES, trainSMILES=trainSMILES, validsPath=validFile)
    print(report[21:])

    return results


def validityDiversity(generatedSMILES, trainSMILES: Optional[List] = None, validsPath=""):
    if trainSMILES is None:
        trainSMILES = []

    # Compute valid molecules
    validMol = []
    rdBase.DisableLog('rdApp.error')
    for smi in generatedSMILES:
        if smi is not None:
            mol_obj = Chem.MolFromSmiles(smi)
            if mol_obj is not None:
                validMol.append(smi)

    totalGenerated = len(generatedSMILES)
    validGenerated = len(validMol)
    try:
        validPercent = str(np.round(validGenerated * 100 / totalGenerated, 2))
    except ZeroDivisionError:
        validPercent = "0"

    # Compute internal diversity | duplicated generated SMILES
    uniqMol = set(validMol)
    dupliNumber = validGenerated - len(uniqMol)
    try:
        dupliPercent = str(dupliNumber / validGenerated * 100)[:4]
    except ZeroDivisionError:
        dupliPercent = "0"

    # Compute external diversity | copies from training set
    if len(trainSMILES) != 0:
        copyNumber = len(uniqMol) - len(uniqMol - set(trainSMILES))
        try:
            copyPercent = str(copyNumber / len(uniqMol) * 100)[:4]
        except ZeroDivisionError:
            copyPercent = "0"
    else:
        copyPercent = "0"

    # Write valid, unique mols to file
    if validsPath != "":
        smUtils.writeSmilesFile(validsPath, uniqMol)

    results = {"valid": validPercent,
               "duplicates": dupliPercent,
               "copies": copyPercent}

    report = "\tValidity and Copies\n\t  "
    report += str("Of %i molecules generated:\n\t\t%d were valid" %
                  (totalGenerated, validGenerated)) + " => " + validPercent + "%\n\t\t"
    report += "of those:\n\t\t  "
    report += str(dupliNumber) + " were duplicates => " + dupliPercent + "%\n"
    if len(trainSMILES) != 0:
        report += "\t\t  " + \
            str(copyNumber) + " were copied from training set => " + \
            copyPercent + "%\n"

    return report, results


def cleanGeneratedMol(mol, notation):
    """
    Cleans padding/start/end tokens from generated mol string.
    Works for both tokenized notations (SELFIES, tokenized SMILES) and plain SMILES.
    """
    if notation.tokenizerFlag or isinstance(notation, SELFIESnotation):
        tokens = notation.tokenize(mol) if isinstance(mol, str) else mol
        cleanTokens = [t for t in tokens if t not in [
            notation.padToken, notation.startToken]]
        if notation.endToken in cleanTokens:
            cleanTokens = cleanTokens[:cleanTokens.index(notation.endToken)]
        return cleanTokens
    else:
        mol = mol.replace(notation.padToken, "").replace(
            notation.startToken, "").split(notation.endToken)[0]
        return mol


def compute_morgan_fps_np(
    smiles_list, morgan_gen, dtype: Any = bool, print_every: int = 0
):
    """
    Compute Morgan fingerprints as numpy arrays, skipping invalid SMILES.
    Returns (X, kept_indices) where X has shape (N, fp_bits) with the given dtype.
    Returns (None, []) if no valid fingerprints can be computed.
    """
    fps, keep = [], []
    n = len(smiles_list)
    for i, smi in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            arr = morgan_gen.GetFingerprintAsNumPy(mol)
            fps.append(arr.astype(dtype, copy=False))
            keep.append(i)
        except Exception:
            continue
        if print_every > 0 and (i + 1) % print_every == 0:
            print(f"\t\t\t  - fingerprints: {i + 1}/{n}")
    if not fps:
        return None, []
    return np.asarray(fps, dtype=dtype, order="C"), keep


def every1_checkpoint(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []
    model.saveModel(model.config["modelPath"].split(
        ".")[0] + "checkpoint_{:d}.pt".format(epoch))
    return True


def every5_checkpoint(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []
    if (epoch % 5) == 0:
        model.saveModel(model.config["modelPath"].split(
            ".")[0] + "checkpoint_{:d}.pt".format(epoch))
        return True
    else:
        return False


def every10_checkpoint(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []
    if (epoch % 10) == 0:
        model.saveModel(model.config["modelPath"].split(
            ".")[0] + "checkpoint_{:d}.pt".format(epoch))
        return True
    else:
        return False
