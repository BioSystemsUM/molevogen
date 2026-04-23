import pickle
from typing import Any, cast
import numpy as np
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator

from molevogen.molevo.utils.loadModels import (
    loadToxicityModels,
    loadNaturalLikenessModel,
)
from .base import EvaluationFunction

# loadSweetModels and loadSweetLargeEnsemble may not be present in all installations;
# they are imported lazily inside the respective class __init__ methods.
_load_models_module = None
try:
    from molevogen.molevo.utils import loadModels as _lm  # type: ignore[import]

    _load_models_module = _lm
except ImportError:
    pass

loadSweetModels = getattr(_load_models_module, "loadSweetModels", None)  # type: ignore[assignment]

try:
    if _load_models_module is None:
        from molevogen.molevo.utils import loadModels as _lm2  # type: ignore[import]

        _load_models_module = _lm2
except ImportError:
    pass

loadSweetLargeEnsemble = getattr(_load_models_module, "loadSweetLargeEnsemble", None)  # type: ignore[assignment]


class ToxicityPrediction(EvaluationFunction):
    """Toxicity Prediction Evaluation Function"""

    def __init__(self, configs):
        super(ToxicityPrediction, self).__init__(maximize=True, worst_fitness=0.0)

        self.toxM = loadToxicityModels(configs)

    def _atomPairsDescriptors(self, listMols, nBits=2048):

        invalids = np.zeros(len(listMols), dtype=bool)
        arr = np.zeros((len(listMols), nBits))

        for i, mol in enumerate(listMols):
            if not mol:
                invalids[i] = True
                mol = Chem.MolFromSmiles("")
            res = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits)
            DataStructs.ConvertToNumpyArray(desc, res)
            arr[i, :] = res

        return arr, invalids

    def _get_fitness_single(self, candidate):
        # Handle both SMILES strings and RDKit Mol objects
        if isinstance(candidate, str):
            mol = Chem.MolFromSmiles(candidate)
        else:
            # Assume it's already an RDKit Mol object
            mol = candidate

        if mol is not None:
            fps = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, 2048)
            DataStructs.ConvertToNumpyArray(desc, fps)
            fps = np.expand_dims(fps, axis=0)
            tox_probs = self.toxM.predict(fps)[0]

            # here 0 is non toxic, so if the probability is low thats good, but we want a higher value for these cases
            p = 0
            count = 0
            for tox in tox_probs:
                if tox > 0.6:
                    p -= 1
                    count += 1
                else:
                    p += 1 - tox

            if count > 2:
                f4 = 0
            elif count == 0:
                f4 = 1
            else:
                f4 = p / 12

            res = f4
        else:
            res = self.worst_fitness
        return res

    def _get_fitness_batch(self, listMols):

        atomPairsArray, invalids = self._atomPairsDescriptors(listMols)
        tox_probs = self.toxM.predict(atomPairsArray)

        # here 0 is non toxic, so if the probability is low thats good, but we want a higher value for these cases
        res = np.zeros(len(atomPairsArray))

        # Less than 3 endpoint over 0.6  => prob calculated
        #    each endpoint over 0.6 = penalty of -1. The rest are inverted and lower the penalty
        c = np.copy(tox_probs)
        c[c > 0.6] = 0.0
        penalty = (np.sum(tox_probs[np.sum(tox_probs > 0.6, axis=1) <= 2] > 0.6, axis=1) * -1.0) + (
            (12 - np.sum(tox_probs[np.sum(tox_probs > 0.6, axis=1) <= 2] > 0.6, axis=1))
            - np.sum(c[np.sum(tox_probs > 0.6, axis=1) <= 2], axis=1)
        )
        res[np.sum(tox_probs > 0.6, axis=1) <= 2] = penalty / 12

        # No endpoint over 0.6 predicted toxicity => non-toxic
        res[np.sum(tox_probs > 0.6, axis=1) == 0] = 1.0

        # More than 2 endpoints over 0.6 => toxic
        res[np.sum(tox_probs > 0.6, axis=1) > 2] = 0.0

        # invalid molecules
        res[invalids] = self.worst_fitness

        return res

    def method_str(self):
        return "Toxicity_Safety"


class SweetnessPrediction(EvaluationFunction):
    """Sweetness Prediction Evaluation Function"""

    def __init__(self, configs):
        super(SweetnessPrediction, self).__init__(maximize=True, worst_fitness=0.0)
        self.config = configs
        if loadSweetModels is None:
            raise ImportError(
                "loadSweetModels is not available in molevogen.molevo.utils.loadModels"
            )
        sweet_loader = cast(Any, loadSweetModels)
        self.m1, self.m2, self.m3 = sweet_loader(self.config)

    def _atomPairsDescriptors(self, listMols, nBits=2048):

        invalids = np.zeros(len(listMols), dtype=bool)
        arr = np.zeros((len(listMols), nBits))

        for i, mol in enumerate(listMols):
            if mol is None:
                invalids[i] = True
                mol = Chem.MolFromSmiles("")
            res = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits)
            DataStructs.ConvertToNumpyArray(desc, res)
            arr[i, :] = res

        return arr, invalids

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""

        mol = Chem.MolFromSmiles(candidate)
        if mol is not None:
            fps = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, 2048)
            DataStructs.ConvertToNumpyArray(desc, fps)
            fps = np.expand_dims(fps, axis=0)
            score1 = self.m1.predict_proba(fps)[0, 1]
            score2 = self.m2.predict_proba(fps)[0, 1]
            score3 = self.m3.predict_proba(fps)[0, 0]
            res = score1 + score2 + score3
            res = res / 3

        else:
            res = self.worst_fitness
        return res

    def _get_fitness_batch(self, listMols):

        atomPairsArray, invalids = self._atomPairsDescriptors(listMols)

        scores = np.zeros((len(listMols), 3))
        scores[:, 0] = self.m1.predict_proba(atomPairsArray)[:, 1]
        scores[:, 1] = self.m2.predict_proba(atomPairsArray)[:, 1]
        scores[:, 2] = self.m3.predict_proba(atomPairsArray)[:, 0]
        scores = np.sum(scores, axis=1) / 3.0

        scores[invalids] = self.worst_fitness

        return scores

    def method_str(self):
        return "Sweetness Prediction"


class SweetnessPredictionEnsemble(EvaluationFunction):
    """Sweetness Prediction Evaluation Function"""

    def __init__(self, configs):
        super(SweetnessPredictionEnsemble, self).__init__(maximize=True, worst_fitness=0.0)
        self.config = configs
        if loadSweetLargeEnsemble is None:
            raise ImportError(
                "loadSweetLargeEnsemble is not available in molevogen.molevo.utils.loadModels"
            )
        ensemble_loader = cast(Any, loadSweetLargeEnsemble)
        self.models_sciKit, self.models_keras = ensemble_loader(self.config)

    def _atomPairsDescriptors(self, listMols, nBits=2048):

        invalids = np.zeros(len(listMols), dtype=bool)
        arr = np.zeros((len(listMols), nBits))

        for i, mol in enumerate(listMols):
            if mol is None:
                invalids[i] = True
                mol = Chem.MolFromSmiles("")
            res = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits)
            DataStructs.ConvertToNumpyArray(desc, res)
            arr[i, :] = res

        return arr, invalids

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""

        mol = Chem.MolFromSmiles(candidate)
        if mol is not None:
            fps = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, 2048)
            DataStructs.ConvertToNumpyArray(desc, fps)
            fps = np.expand_dims(fps, axis=0)

            scores = []
            for model in self.models_sciKit:
                scores.append(model.predict_proba(fps)[0, 1])
            for model in self.models_keras:
                scores.append(model.predict(fps)[0, 0])

            # Dismiss outliers
            scores = sorted(scores)
            to_delete = int(len(scores) * 0.1)
            scores = scores[to_delete:-to_delete]

            # Apply threshold: any <0.4 == 0.0
            if all([x > 0.4 for x in scores]):
                res = np.mean(scores)
            else:
                res = 0.0

        else:
            res = self.worst_fitness
        return res

    def _get_fitness_batch(self, listMols):

        atomPairsArray, invalids = self._atomPairsDescriptors(listMols)

        scores = np.zeros((len(listMols), len(self.models_sciKit) + len(self.models_keras)))

        # Predict with models
        scores[:, : len(self.models_sciKit)] = np.array(
            [
                self.models_sciKit[i].predict_proba(atomPairsArray)[:, 1]
                for i in range(len(self.models_sciKit))
            ]
        ).transpose()
        scores[:, len(self.models_sciKit) :] = np.array(
            [self.models_keras[i].predict(atomPairsArray) for i in range(len(self.models_keras))]
        ).transpose()

        # Dismiss outliers
        scores = np.sort(scores, axis=-1)
        to_discard = int((len(self.models_sciKit) + len(self.models_keras)) * 0.1)
        if to_discard > 0:
            discard_mask = np.zeros_like(scores)
            discard_mask[:, to_discard:-to_discard] = 1
            scores = scores[discard_mask.astype(bool)].reshape((scores.shape[0], -1))

        # Set mean as result
        scores_toRet = np.mean(scores, axis=1)

        # Apply threshold: any <0.4 == 0.0
        scores_toRet[np.any(scores <= 0.4, axis=1)] = 0.0

        # Penalize invalid molecules
        scores_toRet[invalids] = self.worst_fitness

        return scores_toRet

    def method_str(self):
        return "Sweetness Prediction"


class SweetnessPredictionNewEnsemble(EvaluationFunction):
    """Sweetness Prediction Evaluation Function"""

    def __init__(self, configs):
        super(SweetnessPredictionNewEnsemble, self).__init__(maximize=True, worst_fitness=0.0)
        self.config = configs

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""

        mol = list(candidate)

        return self._get_predictions(mol)

    def _get_fitness_batch(self, listMols):

        molecules = [Chem.MolToSmiles(mol) for mol in listMols]
        scores = self._get_predictions(molecules)

        return scores

    def _get_predictions(self, listMols):

        data_smiles = {"SMILES": listMols, "gpu": "1"}

        # before using this function, create a pod and run the classification container
        scores = requests.post("http://localhost:5000/predict", json=data_smiles)
        final_scores = np.array(scores.json())
        final_scores[final_scores < 0.0] = 0.0

        return final_scores

    def method_str(self):
        return "Sweetness Prediction"


class NaturalProductScore(EvaluationFunction):
    """Natural ProductScore Evaluation Function"""

    def __init__(self):
        super(NaturalProductScore, self).__init__(maximize=True, worst_fitness=0.0)
        self.np_model = loadNaturalLikenessModel()

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""
        mol = Chem.MolFromSmiles(candidate)
        if mol is not None:
            np_score = self.np_model([mol])[0]

            # np_score values between -5 and 5, to normalize between 0-1 we sum 5 and divide by 10
            res = (np_score + 5) / 10
        else:
            res = self.worst_fitness
        return res

    def _get_fitness_batch(self, listMols):
        """candidate :  Candidate beeing evaluated"""

        listScores = np.array(self.np_model(listMols))
        listScores = (listScores + 5) / 10
        return listScores

    def method_str(self):
        return "Natural Product Score"


class drd2Activity(EvaluationFunction):
    """Scores based on an ECFP classifier for activity."""

    def __init__(self, configs):
        super(drd2Activity, self).__init__(maximize=True, worst_fitness=0.0)
        with open(configs.svmDRD2, "rb") as f:
            self.clf = pickle.load(f)

    def fingerprints_from_mol_single(self, mol):
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=3, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
        fp = gen.GetSparseCountFingerprint(mol)
        size = 2048
        nfp = np.zeros((1, size), np.int32)
        for idx, v in fp.GetNonzeroElements().items():
            nidx = idx % size
            nfp[0, nidx] += int(v)
        return nfp

    def _fingerprints_from_mol_batched(self, listMols):
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=3, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
        size = 2048
        nfp = np.zeros((len(listMols), size), np.int32)
        invalids = np.zeros(len(listMols), dtype=bool)

        for i, mol in enumerate(listMols):
            if mol:
                fp = gen.GetSparseCountFingerprint(mol)
                for idx, v in fp.GetNonzeroElements().items():
                    nidx = idx % size
                    nfp[i, nidx] += int(v)
            else:
                invalids[i] = True
        return nfp, invalids

    def _get_fitness_single(self, smile):
        mol = Chem.MolFromSmiles(smile)
        if mol:
            fp = self.fingerprints_from_mol_single(mol)
            score = self.clf.predict_proba(fp)[:, 1]
            return float(score)
        return self.worst_fitness

    def _get_fitness_batch(self, listMols):

        fingerprints, invalids = self._fingerprints_from_mol_batched(listMols)

        listScores = self.clf.predict_proba(fingerprints)[:, 1]

        listScores[invalids] = self.worst_fitness

        return listScores

    def method_str(self):
        return "drd2"
