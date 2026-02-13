from __future__ import annotations
from typing import TYPE_CHECKING

from .representations import smUtils

import pickle
import requests
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import rdBase
rdBase.DisableLog('rdApp.error')

if TYPE_CHECKING:
    from .torcha.models.AE.torch_ae import torchAE
    from .torcha.base_model import baseModel


class baseMetric:
    def __init__(self, epochTrigger=1):
        self.epochTrigger = epochTrigger

    def eval(self, currentEpoch: int, model: baseModel, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        if (currentEpoch % self.epochTrigger) != 0:
            return None
        else:
            return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        raise NotImplementedError

    def name(self):
        raise NotImplementedError


class checkpointSave(baseMetric):
    def _eval(self, currentEpoch: int, model: baseModel, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        # Pass epoch parameter so saveModel creates epoch_checkpoints/epoch_N/ structure
        model.saveModel(model.config["modelPath"], epoch=currentEpoch)
        return True

    def name(self):
        return "checkpoint"


class samplingMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, epochTrigger=10, **kwargs):
        super(samplingMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        generatedMOLS = model.generateMols(
            quantity=self.sampleQuantity, outFile="")

        if isinstance(generatedMOLS[0], list):
            generatedMOLS = []
            for mol in generatedMOLS:
                molStr = ''.join(mol).replace(model.notation.padToken, "").replace(
                    model.notation.startToken, "").split(model.notation.endToken)[0]
                generatedMOLS.append(molStr)
        else:
            generatedMOLS = [mol.replace(model.notation.padToken, "").replace(
                model.notation.startToken, "").split(model.notation.endToken)[0] for mol in generatedMOLS]

        generatedSMILES = model.notation.toSMILES(generatedMOLS)
        trainSMILES = model.notation.toSMILES(listMolecules)

        results = validityDiversity(
            generatedSMILES, trainSMILES=trainSMILES)[1]

        print("\t\t\tPercent valid generated:\t", results["valid"], "%")
        print("\t\t\tPercent dupli generated:\t", results["duplicates"], "%")
        return results

    def name(self):
        return "sampling_eval"


class finetuneMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, **kwargs):
        super(finetuneMetric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        generatedMOLS = model.generateMols(
            quantity=self.sampleQuantity, outFile="")

        generatedMOLS = [SMILE.replace(model.notation.padToken, "").replace(
            model.notation.startToken, "").split(model.notation.endToken)[0] for SMILE in generatedMOLS]

        generatedSMILES = model.notation.toSMILES(generatedMOLS)
        trainSMILES = model.notation.toSMILES(listMolecules)

        return validityDiversity(generatedSMILES, trainSMILES=trainSMILES, validsPath=model.config["genVALIDSPath"].split(".")[0] + "_" + str(currentEpoch) + ".smi")[1]

    def name(self):
        return "finetuning_eval"


class sweetnessMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, gpu='1', **kwargs):
        super(sweetnessMetric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity
        self.gpu = gpu

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        generatedMOLS = model.generateMols(
            quantity=self.sampleQuantity, outFile="")
        generatedMOLS = [mol.replace(model.notation.padToken, "").replace(model.notation.startToken, "").split(
            model.notation.endToken)[0] for mol in generatedMOLS]

        generatedSMILES = model.notation.toSMILES(generatedMOLS)

        data_smiles = {'SMILES': generatedSMILES, 'gpu': self.gpu}

        # before using this function, create a pod and run the classification container
        scores = requests.post(
            'http://localhost:5000/predict', json=data_smiles, timeout=30)
        final_scores = np.array(scores.json())
        final_scores[final_scores < 0.0] = 0.0

        return final_scores

    def name(self):
        return "sweetness_eval"

    def __getstate__(self):
        return {"sampleQuantity": self.sampleQuantity, "epochTrigger": self.epochTrigger}

    def __setstate__(self, params):
        self.sampleQuantity = params["sampleQuantity"]
        self.epochTrigger = params["epochTrigger"]


class reconstructionMetric(baseMetric):
    def __init__(self, epochTrigger=10, **kwargs):
        super(reconstructionMetric, self).__init__(epochTrigger, **kwargs)

    def _eval(self, currentEpoch: int, model: torchAE, listMolecules=None):
        if listMolecules is None:
            listMolecules = []

        reconstMols = model.reconstructMols(model.inputPrep(listMolecules))

        tempValids, tempTotalChar, totalChar = [0]*3

        for i, startMol in enumerate(listMolecules):

            # Remove padding
            if isinstance(startMol, list):  # If list of tokens
                startMol = ''.join(startMol)
            startMol = startMol.replace(model.notation.padToken, "").replace(
                model.notation.startToken, "").split(model.notation.endToken)[0]
            try:
                reconstMols[i] = reconstMols[i].replace(model.notation.padToken, "").replace(
                    model.notation.startToken, "").split(model.notation.endToken)[0]
            except IndexError:
                reconstMols[i] = ""

            # Convert to tokens
            startIntList, reconIntList = model.notation.toIntList(
                [startMol, reconstMols[i]])

            # Token to token reconstruction
            truTem = 0
            for j, startInt in enumerate(startIntList):

                try:
                    reconInt = reconIntList[j]
                except IndexError:
                    reconInt = -1

                if reconInt == startInt:
                    truTem += 1

            tempTotalChar += truTem
            totalChar += len(startIntList)

        # Validity
        reconSMILES = model.notation.toSMILES(reconstMols)
        for reconSMILE in reconSMILES:
            if reconSMILE != None:
                mol = Chem.MolFromSmiles(reconSMILE)
                if mol != None:
                    tempValids += 1

        # calc metrics
        totalTempPercent = round(tempTotalChar / totalChar * 100, 2)
        totalValdPercent = round(tempValids / len(listMolecules) * 100, 2)

        print("\t\t\tmean char reconstruction:\t", totalTempPercent, "%")
        print("\t\t\ttotal valid reconstructed:\t", totalValdPercent, "%")

        return totalTempPercent, totalValdPercent

    def name(self):
        return "reconstruction_eval"


class perturbMetric(baseMetric):
    def __init__(self, noise=False, stds=None, epochTrigger=10, **kwargs):
        super(perturbMetric, self).__init__(epochTrigger, **kwargs)
        self.noise = noise
        if stds is None or len(stds) == 0:
            self.stds = [0.1]  # Default std for perturbation is 0.1
        else:
            self.stds = stds  # List of stds to perturb

    def _eval(self, currentEpoch: int, model: torchAE, listMolecules=None):
        if listMolecules is None:
            listMolecules = []

        perturbMols = model.perturbMols(model.inputPrep(
            listMolecules), noise=self.noise, stds=self.stds)

        validFreq: dict[float, float] = {x: 0.0 for x in self.stds}
        validSMIL = {x: [] for x in self.stds}

        for std in self.stds:
            perturbed_std = [mol.replace(model.notation.padToken, "").replace(
                model.notation.startToken, "").split(model.notation.endToken)[0] for mol in perturbMols[std]]
            listSMILES = model.notation.toSMILES(perturbed_std)

            for smil in listSMILES:
                if smil is None:
                    continue

                mol = Chem.MolFromSmiles(smil)

                if mol != None:
                    validFreq[std] += 1
                    validSMIL[std] += [smil]

            validFreq[std] = (validFreq[std]*100) / (len(listSMILES))
            print("\tDistance:", std if len(str(std)) > 3 else str(
                std)+"0", "->", np.round(validFreq[std], 3), "%")

        return validFreq

    def name(self):
        return "perturb_eval"


class smoothnessMetric(baseMetric):
    def __init__(self, epochTrigger=10, **kwargs):
        super(smoothnessMetric, self).__init__(epochTrigger, **kwargs)

    def _eval(self, currentEpoch: int, model: torchAE, listMolecules=None):
        if listMolecules is None:
            listMolecules = []
        results = []
        for noise, stds in zip((False, True), ([0.00, 0.05, 0.10, 0.25, 0.4], [0.1, 0.5, 1.0, 1.5])):

            perturb_metric = perturbMetric(
                noise=noise, stds=stds, epochTrigger=1)

            results.append(perturb_metric._eval(
                currentEpoch, model, listMolecules=listMolecules))
            print()

        return results

    def name(self):
        return "smoothness_eval"


##########################################################################
##########################################################################

def validityANDCopies(generatedFile, validFile, notation, activeFile="", intra=True):
    """
    Perform a analisys of generated SMILES, determining validity, duplicates and direct copies from actives set (only if intra is false).
        generatedFile:  file containing generated SMILES, 1 per line
        validFile: file to write SMILES determined to be valid. Its contents will be overwritten
        activeFile: file containing active SMILES, 1 per line
        intra: whether to evaluate direct copies from actives set
    """

    # Read molecules from files
    generatedMOLS = smUtils.readSmilesFile(generatedFile)
    generatedSMILES = notation.toSMILES(generatedMOLS)
    if not intra and activeFile != "":
        trainSMILES = smUtils.readSmilesFile(activeFile)
    else:
        trainSMILES = []

    report = validityDiversity(
        generatedSMILES, trainSMILES=trainSMILES, validsPath=validFile)[0]
    print(report[21:])

    return report


def validityDiversity(generatedSMILES, trainSMILES=None, validsPath=""):
    if trainSMILES is None:
        trainSMILES = []

    # Compute valid molecules
    validMol = []
    rdBase.DisableLog('rdApp.error')
    for smi in generatedSMILES:
        if not smi is None:
            mol_obj = Chem.MolFromSmiles(smi)
            if not mol_obj is None:
                validMol.append(smi)  # keep valid SMILES

    totalGenerated = len(generatedSMILES)
    validGenerated = len(validMol)
    try:
        validPercent = str(np.round(validGenerated*100/totalGenerated, 2))
    except ZeroDivisionError:
        validPercent = "0"

    # Compute internal diversity | duplicated generated SMILES
    uniqMol = set(validMol)
    dupliNumber = validGenerated-len(uniqMol)
    try:
        dupliPercent = str(dupliNumber / validGenerated * 100)[:4]
    except ZeroDivisionError:
        dupliPercent = "0"

    # Compute external diversity | copies from training set
    if len(trainSMILES) != 0:
        copyNumber = len(uniqMol) - len(uniqMol-set(trainSMILES))
        try:
            copyPercent = str(copyNumber / len(uniqMol) * 100)[:4]
        except ZeroDivisionError:
            copyPercent = "0"
    else:
        copyPercent = "0"

    # Write valid, unique mols to file
    if validsPath != "":
        smUtils.writeSmilesFile(validsPath, uniqMol)

    # Compile results
    results = {"valid": validPercent,
               "duplicates": dupliPercent,
               "copies": copyPercent}

    # Produce report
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


def sampling_eval(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []

    if epoch % 1 == 0:
        generatedMOLS = model.generateMols(quantity=1024, outFile="")

        generatedMOLS = [SMILE.replace(model.notation.padToken, "").replace(
            model.notation.startToken, "").split(model.notation.endToken)[0] for SMILE in generatedMOLS]

        generatedSMILES = model.notation.toSMILES(generatedMOLS)

        results = validityDiversity(generatedSMILES, trainSMILES=listSMILES)[1]

        print("\t\t\tPercent valid generated:\t", results["valid"], "%")
        print("\t\t\tPercent dupli generated:\t", results["duplicates"], "%")

        return results

    else:
        return None


def finetuning_eval(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []

    generatedMOLS = model.generateMols(quantity=10240, outFile="")

    generatedMOLS = [SMILE.replace(model.notation.padToken, "").replace(
        model.notation.startToken, "").split(model.notation.endToken)[0] for SMILE in generatedMOLS]

    generatedSMILES = model.notation.toSMILES(generatedMOLS)

    return validityDiversity(generatedSMILES, trainSMILES=listSMILES, validsPath=model.config["genVALIDSPath"].split(".")[0] + "_" + str(epoch) + ".smi")[1]


def sweetness_eval(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []

    generatedMOLS = model.generateMols(quantity=2560, outFile="")
    generatedMOLS = [SMILE.replace(model.notation.padToken, "").replace(
        model.notation.startToken, "").split(model.notation.endToken)[0] for SMILE in generatedMOLS]

    generatedSMILES = model.notation.toSMILES(generatedMOLS)

    fngPrt = np.zeros((len(generatedSMILES), 2048))

    for i, SMILE in enumerate(generatedSMILES):
        try:
            mol = Chem.MolFromSmiles(SMILE)
            fngPrt[i] = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, 2048)
        except (TypeError, AttributeError):
            fngPrt[i] = 0
    svmPath = model.config["svmPath"]
    SVM = pickle.load(open(svmPath, 'rb'))

    return SVM.predict_proba(fngPrt)[:, 1]


def reconstruction_eval(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []

    if (epoch % 10) != 0:
        return None

    genrSMILES = model.reconstructMols(model.inputPrep(listSMILES))

    tempValids = 0
    tempTotalChar = 0
    totalChar = 0

    for i in range(len(listSMILES)):
        SMILESinto = listSMILES[i].replace(model.notation.padToken, "").replace(
            model.notation.startToken, "").split(model.notation.endToken)[0]
        try:
            SMILEStemp = genrSMILES[i].replace(model.notation.padToken, "").replace(
                model.notation.startToken, "").split(model.notation.endToken)[0]
        except IndexError:
            SMILEStemp = ""
        truTem = 0

        for j in range(len(SMILESinto)):
            inChar = SMILESinto[j]

            try:
                teChar = SMILEStemp[j]
            except IndexError:
                teChar = " "

            if teChar == inChar:
                truTem += 1

        tempTotalChar += truTem
        totalChar += len(SMILESinto)

        # SMILES validity
        SMILEStemp = SMILEStemp.replace(model.notation.padToken, "").replace(
            model.notation.startToken, "").split(model.notation.endToken)[0]
        mol = Chem.MolFromSmiles(SMILEStemp)
        if mol != None:
            tempValids += 1

    totalTempPercent = round(tempTotalChar / totalChar * 100, 2)
    totalValdPercent = round(tempValids / len(listSMILES) * 100, 2)

    print("\t\t\tmean char reconstruction:\t", totalTempPercent, "%")
    print("\t\t\ttotal valid reconstructed:\t", totalValdPercent, "%")

    return totalTempPercent, totalValdPercent


def smoothness_eval(epoch, model, listSMILES=None):
    if listSMILES is None:
        listSMILES = []

    if (epoch % 10) != 0:
        return None

    results = []

    for noise, stds in zip((False, True), ([0.00, 0.05, 0.10, 0.25, 0.4], [0.1, 0.5, 1.0, 1.5])):

        results.append(perturb_eval(
            epoch, model, listSMILES=listSMILES, noise=noise, stds=stds))
        print()

    return results


def perturb_eval(epoch, model, listSMILES=None, noise=False, stds=None):
    if listSMILES is None:
        listSMILES = []
    if stds is None or len(stds) == 0:
        stds = [0.1]

    generSMILES = model.perturbMols(
        model.inputPrep(listSMILES), noise=noise, stds=stds)

    validFreq: dict[float, float] = {x: 0.0 for x in stds}
    validSMIL = {x: [] for x in stds}

    for std in stds:
        listSMILES = generSMILES[std]

        for smil in listSMILES:
            mol = Chem.MolFromSmiles(smil)

            if mol != None:
                validFreq[std] += 1
                validSMIL[std] += [smil]

        validFreq[std] = (validFreq[std]*100) / (len(listSMILES))
        print("\tDistance:", std if len(str(std)) > 3 else str(
            std)+"0", "->", np.round(validFreq[std], 3), "%")

    return validFreq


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
