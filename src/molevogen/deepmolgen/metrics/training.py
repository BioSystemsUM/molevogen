from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
from rdkit import Chem

from .base import baseMetric
from .utils import cleanGeneratedMol, validityDiversity
from ..torcha.base_model import baseModel
from ..torcha.models.AE.torch_ae import torchAE


class checkpointSave(baseMetric):
    """Saves checkpoints every `epochTrigger` epochs and/or whenever validation loss improves.

    `epochTrigger` only -> periodic; `best=True` only -> best val loss; both -> both.
    Periodic checkpoints go to epoch_checkpoints/epoch_N, the best one to best_checkpoint/epoch_N
    (replaced on each improvement).
    """

    def __init__(self, epochTrigger=None, best=False):
        if epochTrigger is None and not best:
            epochTrigger = 1
        super().__init__(epochTrigger if epochTrigger is not None else 1)
        self.every = epochTrigger
        self.best = best
        self.bestValLoss = float("inf")

    def eval(
        self,
        currentEpoch: int,
        model: baseModel,
        listMolecules: Optional[List] = None,
        isFinalEpoch: bool = False,
    ):
        saved = False
        if self.every is not None and currentEpoch % self.every == 0:
            self._save(model, currentEpoch)
            saved = True
        if self.best:
            valLoss = getattr(model, "lastValLoss", None)
            if valLoss is not None and valLoss < self.bestValLoss:
                self.bestValLoss = valLoss
                self._save(model, currentEpoch, subdir="best_checkpoint")
                print(f"\t\tNew best val loss {valLoss} -> best_checkpoint/epoch_{currentEpoch}")
                saved = True
        return True if saved else None

    @staticmethod
    def _save(model: baseModel, currentEpoch: int, subdir: Optional[str] = None):
        target_path = model.config["modelPath"].split(".")[0] + "checkpoint_{:d}.pt".format(
            currentEpoch
        )
        if subdir is None:
            try:
                model.saveModel(target_path, epoch=currentEpoch)
            except TypeError:
                model.saveModel(target_path)
            return
        # Keep only the current best
        shutil.rmtree(Path(target_path).parent / subdir, ignore_errors=True)
        model.saveModel(target_path, epoch=currentEpoch, subdir=subdir)

    def name(self):
        return "checkpoint"


def checkpointEvery5():
    return checkpointSave(epochTrigger=5)


def checkpointEvery10():
    return checkpointSave(epochTrigger=10)


def checkpointEveryEpoch():
    return checkpointSave(epochTrigger=1)


def checkpointBest():
    return checkpointSave(best=True)


class samplingMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, epochTrigger=10, **kwargs):
        super(samplingMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)

        cleanedMOLS = []
        for mol in generatedMOLS:
            cleanedMol = cleanGeneratedMol(mol, model.notation)
            cleanedMOLS.append(cleanedMol)

        generatedSMILES = model.notation.toSMILES(cleanedMOLS)
        trainSMILES = model.notation.toSMILES(listMolecules)

        results = validityDiversity(generatedSMILES, trainSMILES=trainSMILES)[1]

        print("\t\t\tPercent valid generated:\t", results["valid"], "%")
        print("\t\t\tPercent dupli generated:\t", results["duplicates"], "%")
        return results

    def name(self):
        return "sampling_eval"


def samplingEveryEpoch():
    return samplingMetric(epochTrigger=1)


def samplingEvery5():
    return samplingMetric(epochTrigger=5)


def samplingEvery10():
    return samplingMetric(epochTrigger=10)


class finetuneMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, **kwargs):
        super(finetuneMetric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)

        cleanedMOLS = []
        for mol in generatedMOLS:
            cleanedMol = cleanGeneratedMol(mol, model.notation)
            cleanedMOLS.append(cleanedMol)

        generatedSMILES = model.notation.toSMILES(cleanedMOLS)
        trainSMILES = model.notation.toSMILES(listMolecules)

        return validityDiversity(
            generatedSMILES,
            trainSMILES=trainSMILES,
            validsPath=model.config["genVALIDSPath"].split(".")[0] + f"_{currentEpoch}.smi",
        )[1]

    def name(self):
        return "finetuning_eval"


class reconstructionMetric(baseMetric):
    def __init__(self, epochTrigger=10, **kwargs):
        super(reconstructionMetric, self).__init__(epochTrigger, **kwargs)

    def _eval(self, currentEpoch: int, model: torchAE, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        reconstMols = model.reconstructMols(model.inputPrep(listMolecules))

        tempValids, tempTotalChar, totalChar = [0] * 3

        for i, startMol in enumerate(listMolecules):
            cleanedStartMol = cleanGeneratedMol(startMol, model.notation)
            try:
                cleanedReconstMol = cleanGeneratedMol(reconstMols[i], model.notation)
            except IndexError:
                cleanedReconstMol = ""

            startIntList, reconIntList = model.notation.toIntList(
                [cleanedStartMol, cleanedReconstMol]
            )

            truTem = 0
            for j, startInt in enumerate(startIntList):
                reconInt = reconIntList[j] if j < len(reconIntList) else -1
                if reconInt == startInt:
                    truTem += 1

            tempTotalChar += truTem
            totalChar += len(startIntList)

        reconSMILES = model.notation.toSMILES(reconstMols)
        for reconSMILE in reconSMILES:
            if reconSMILE is not None:
                mol = Chem.MolFromSmiles(reconSMILE)
                if mol is not None:
                    tempValids += 1

        totalTempPercent = round(tempTotalChar / totalChar * 100, 2)
        totalValdPercent = round(tempValids / len(listMolecules) * 100, 2)

        print("\t\t\tmean char reconstruction:\t", totalTempPercent, "%")
        print("\t\t\ttotal valid reconstructed:\t", totalValdPercent, "%")

        return totalTempPercent, totalValdPercent

    def name(self):
        return "reconstruction_eval"


def reconstructionEveryEpoch():
    return reconstructionMetric(epochTrigger=1)


def reconstructionEvery5():
    return reconstructionMetric(epochTrigger=5)


def reconstructionEvery10():
    return reconstructionMetric(epochTrigger=10)


class perturbMetric(baseMetric):
    def __init__(self, noise=False, stds: Optional[List] = None, epochTrigger=10, **kwargs):
        super(perturbMetric, self).__init__(epochTrigger, **kwargs)
        self.noise = noise
        self.stds = stds if stds is not None else [0.1]

    def _eval(self, currentEpoch: int, model: torchAE, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        perturbMols = model.perturbMols(
            model.inputPrep(listMolecules), noise=self.noise, stds=self.stds
        )

        validFreq = {x: 0.0 for x in self.stds}

        for std in self.stds:
            cleanedMols = [cleanGeneratedMol(mol, model.notation) for mol in perturbMols[std]]
            listSMILES = model.notation.toSMILES(cleanedMols)

            validCount = 0
            for smil in listSMILES:
                if smil is None:
                    continue
                mol = Chem.MolFromSmiles(smil)
                if mol is not None:
                    validCount += 1

            validFreq[std] = (validCount * 100) / len(listSMILES)
            print("\tDistance:", f"{std:.2f}", "->", np.round(validFreq[std], 3), "%")

        return validFreq

    def name(self):
        return "perturb_eval"


class smoothnessMetric(baseMetric):
    def __init__(self, epochTrigger=10, **kwargs):
        super(smoothnessMetric, self).__init__(epochTrigger, **kwargs)

    def _eval(self, currentEpoch: int, model: torchAE, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        results = []
        for noise, stds in zip(
            (False, True), ([0.00, 0.05, 0.10, 0.25, 0.4], [0.1, 0.5, 1.0, 1.5])
        ):
            perturb_eval = perturbMetric(noise=noise, stds=stds, epochTrigger=1)

            results.append(perturb_eval._eval(currentEpoch, model, listMolecules=listMolecules))
            print()

        return results

    def name(self):
        return "smoothness_eval"


def smoothnessEveryEpoch():
    return smoothnessMetric(epochTrigger=1)


def smoothnessEvery5():
    return smoothnessMetric(epochTrigger=5)
