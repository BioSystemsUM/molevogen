from .tartarus.filter_ import process_molecule
import sascorer
import sys
import os

from abc import ABCMeta, abstractmethod
import pickle
import os
from loadModels import get_config_from_json, loadToxicityModels, loadNaturalLikenessModel
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Descriptors import MolWt, qed, MolLogP
from rdkit.Chem import Crippen
from rdkit.Chem import GetSymmSSSR
from rdkit.Chem import RDConfig
from rdkit.Chem import EnumerateStereoisomers
from rdkit.Chem.EnumerateStereoisomers import StereoEnumerationOptions
from time import time
import subprocess
import numpy as np
import requests
import time
import uuid
from molevogen.molevo.optimization.tartarus.docking import run_docking_6y2f, check_energy, generate_unique_file_name, run_docking_4lde, run_docking_1syh
from functools import reduce

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '../tartarus/'))
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))


# from loadModels import get_config_from_json, loadToxicityModels, loadSweetModels, loadSweetLargeEnsemble, loadNaturalLikenessModel


# from gnina.gnina_pipeline import Timeout
# from ensemble_pipeline import interface_to_run_ensemble

# tartarus


class EvaluationFunction:
    """
    This abstract class should be extended by all evaluation functions.

    """
    __metaclass__ = ABCMeta

    def __init__(self, maximize=True, worst_fitness=-1.0):
        self.worst_fitness = worst_fitness
        self.maximize = maximize

    @abstractmethod
    def _get_fitness_single(self, candidate):
        """
        Candidate :  Candidate beeing evaluated
        """
        return

    @abstractmethod
    def _get_fitness_batch(self, listMols):
        """
        listMols :  List of rdKit Mols beeing evaluated
        """
        return

    def get_fitness(self, candidate, batched):
        if batched:
            return self._get_fitness_batch(candidate)
        else:
            return self._get_fitness_single(candidate)

    @abstractmethod
    def method_str(self):
        return

    @abstractmethod
    def short_str(self):
        return ""

    def __str__(self):
        return self.method_str()

    def __call__(self, candidate, batched):
        return self.get_fitness(candidate, batched)


class DummiEvalFunction(EvaluationFunction):

    def get_fitness(self, smile):
        """
        candidate :  Candidate beeing evaluated
        args: additional arguments
        """
        return sum(smile) / len(smile)

    def method_str(self):
        return "Dummi"


class AggregatedSum(EvaluationFunction):
    """
    Aggredated Sum Evaluation Function 

    Arguments:
        fevaluation (list): list of evaluation functions
        tradeoffs (list) : tradeoff values for each evaluation function. If None, all functions have the same weight

    """

    def __init__(self, fevaluation, tradeoffs=None, maximize=True):
        super(AggregatedSum, self).__init__(
            maximize=maximize, worst_fitness=0.0)
        self.fevaluation = fevaluation
        if tradeoffs and len(tradeoffs) == len(fevaluation):
            self.tradeoffs = np.array(tradeoffs)
        else:
            self.tradeoffs = np.array(
                [1/len(self.fevaluation)] * (len(self.fevaluation)))

    def _get_fitness_single(self, candidate):
        res = []
        for f in self.fevaluation:
            res.append(f._get_fitness_single(candidate))
        return np.dot(res, self.tradeoffs)

    def _get_fitness_batch(self, listMols):

        evals = []
        for f in self.fevaluation:
            evals.append(f._get_fitness_batch(listMols))
        evals = np.transpose(np.array(evals))
        res = np.dot(evals, self.tradeoffs)
        return res

    def method_str(self):
        return "Aggregated Sum = " + reduce(lambda a, b: a+" "+b, [f.method_str() for f in self.fevaluation], "")


class logP(EvaluationFunction):
    """ 
    Octanol–water partition coefficient (logP)

    Args:
        maximize (bool): Whether to maximize or minimize logP.
        worst_fitness (float): Worst fitness value for invalid molecules.
        threshold (float, optional): If provided, returns 1.0 for molecules meeting the threshold,
                                   0.0 otherwise. Threshold behavior depends on maximize parameter:
                                   - If maximize=True: returns 1.0 if logP >= threshold
                                   - If maximize=False: returns 1.0 if logP <= threshold
                                   If None (default), returns raw logP score.
    """

    def __init__(self, maximize=True, worst_fitness=-100.0, threshold=None):
        super(logP, self).__init__(
            maximize=maximize, worst_fitness=worst_fitness)
        self.threshold = threshold

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = Chem.MolFromSmiles(candidate)

        if mol:
            raw_score = Chem.Descriptors.MolLogP(mol)
            if self.threshold is not None:
                if self.maximize:
                    score = 1.0 if raw_score >= self.threshold else 0.0
                else:
                    score = 1.0 if raw_score <= self.threshold else 0.0
            else:
                score = raw_score
        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for mol in listMols:
            if mol:
                raw_score = Chem.Descriptors.MolLogP(mol)
                if self.threshold is not None:
                    if self.maximize:
                        score = 1.0 if raw_score >= self.threshold else 0.0
                    else:
                        score = 1.0 if raw_score <= self.threshold else 0.0
                else:
                    score = raw_score
                listScore.append(score)
            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "logP"


class thresholding(EvaluationFunction):
    """ Saturate score under | over set threshold"""

    def __init__(self, fevaluation, threshold=0.0, over=True):
        super(thresholding, self).__init__(maximize=fevaluation.maximize,
                                           worst_fitness=fevaluation.worst_fitness)
        self.fevaluation = fevaluation
        self.threshold = threshold
        self.over = over

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        score = self.fevaluation._get_fitness_single(candidate)

        if (self.over and score > self.threshold) or (not self.over and score < self.threshold):
            score = self.threshold

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = self.fevaluation._get_fitness_batch(listMols)
        listScore = np.array(listScore)

        if self.over:
            listScore[listScore > self.threshold] = self.threshold
        else:
            listScore[listScore < self.threshold] = self.threshold

        return listScore

    def method_str(self):
        return self.fevaluation.method_str()


class syntheticAccessibility(EvaluationFunction):
    """
    Synthetic Accessibility (SA)

    Args:
        threshold (float, optional): If provided, returns 1.0 for molecules with SA <= threshold,
                                   0.0 otherwise. If None (default), returns raw SA score.
    """

    def __init__(self, threshold=None):
        super(syntheticAccessibility, self).__init__(
            maximize=False, worst_fitness=10.0)
        self.threshold = threshold

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        mol = Chem.MolFromSmiles(candidate)

        if mol:
            raw_score = sascorer.calculateScore(mol)
            if self.threshold is not None:
                score = 1.0 if raw_score <= self.threshold else 0.0
            else:
                score = raw_score
        else:
            # When molecule fails to parse
            if self.threshold is not None:
                score = 0.0  # Failed molecules don't pass any threshold
            else:
                score = self.worst_fitness  # Use raw worst_fitness only for non-threshold mode

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for mol in listMols:
            if mol:
                raw_score = sascorer.calculateScore(mol)
                if self.threshold is not None:
                    score = 1.0 if raw_score <= self.threshold else 0.0
                else:
                    score = raw_score
                listScore.append(score)
            else:
                # When molecule fails to parse
                if self.threshold is not None:
                    # Failed molecules don't pass any threshold
                    listScore.append(0.0)
                else:
                    # Use raw worst_fitness only for non-threshold mode
                    listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "SA"


class numberLargeRings(EvaluationFunction):
    """number of large rings"""

    def __init__(self):
        super(numberLargeRings, self).__init__(
            maximize=False, worst_fitness=10.0)

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = Chem.MolFromSmiles(candidate)

        if mol:
            ringsSize = [len(ring) for ring in GetSymmSSSR(mol)]

            if len(ringsSize) > 0:  # has rings
                largestRing = max(ringsSize)  # penalize largest ring
                if largestRing > 6:
                    return largestRing - 6.0

            return 0.0

        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for mol in listMols:
            if mol:
                ringsSize = [len(ring) for ring in GetSymmSSSR(mol)]
                if len(ringsSize) > 0:  # has rings
                    largestRing = max(ringsSize)  # penalize largest ring
                    if largestRing > 6:
                        score = largestRing - 6.0
                    else:
                        score = 0.0
                else:
                    score = 0.0
                listScore.append(score)

            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "largeRings"


class drd2Activity(EvaluationFunction):
    """Scores based on an ECFP classifier for activity."""

    def __init__(self, configs):
        super(drd2Activity, self).__init__(maximize=True, worst_fitness=0.0)
        with open(configs.svmDRD2, "rb") as f:
            self.clf = pickle.load(f)

    def fingerprints_from_mol_single(cls, mol):
        fp = AllChem.GetMorganFingerprint(
            mol, 3, useCounts=True, useFeatures=True)
        size = 2048
        nfp = np.zeros((1, size), np.int32)
        for idx, v in fp.GetNonzeroElements().items():
            nidx = idx % size
            nfp[0, nidx] += int(v)
        return nfp

    def _fingerprints_from_mol_batched(self, listMols):
        size = 2048
        nfp = np.zeros((len(listMols), size), np.int32)
        invalids = np.zeros(len(listMols), np.bool)

        for i, mol in enumerate(listMols):
            if mol:
                fp = AllChem.GetMorganFingerprint(
                    mol, 3, useCounts=True, useFeatures=True)
                for idx, v in fp.GetNonzeroElements().items():
                    nidx = idx % size
                    nfp[i, nidx] += int(v)
            else:
                invalids[i] = True
        return nfp, invalids

    def _get_fitness_single(self, smile):
        mol = Chem.MolFromSmiles(smile)
        if mol:
            fp = self._fingerprints_from_mol_single(mol)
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


class QED(EvaluationFunction):
    """
    Quantitative Estimation of Drug-likeness (QED)

    Args:
        threshold (float, optional): If provided, returns 1.0 for molecules with QED >= threshold,
                                   0.0 otherwise. If None (default), returns raw QED score.
    """

    def __init__(self, threshold=None):
        super(QED, self).__init__(maximize=True, worst_fitness=0)
        self.threshold = threshold

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        mol = Chem.MolFromSmiles(candidate)

        if mol:
            raw_score = qed(mol)
            if self.threshold is not None:
                score = 1.0 if raw_score >= self.threshold else 0.0
            else:
                score = raw_score
        else:
            # When molecule fails to parse
            if self.threshold is not None:
                score = 0.0  # Failed molecules don't pass any threshold
            else:
                score = self.worst_fitness  # Use raw worst_fitness only for non-threshold mode

        return score

    def _get_fitness_batch(self, listMols):
        """
        candidate :  Candidate beeing evaluated
        """
        listScore = []
        for mol in listMols:
            if mol:
                try:
                    raw_score = qed(mol)
                    if self.threshold is not None:
                        score = 1.0 if raw_score >= self.threshold else 0.0
                    else:
                        score = raw_score
                    listScore.append(score)
                except Chem.rdchem.MolSanitizeException:
                    # When molecule sanitization fails
                    if self.threshold is not None:
                        # Failed molecules don't pass any threshold
                        listScore.append(0.0)
                    else:
                        listScore.append(self.worst_fitness)
            else:
                # When molecule fails to parse
                if self.threshold is not None:
                    # Failed molecules don't pass any threshold
                    listScore.append(0.0)
                else:
                    listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "QED"


class ToxicityPrediction(EvaluationFunction):
    """ Toxicity Prediction Evaluation Function """

    def __init__(self, configs):
        super(ToxicityPrediction, self).__init__(
            maximize=True, worst_fitness=0.0)

        self.toxM = loadToxicityModels(configs)

    def _atomPairsDescriptors(self, listMols, nBits=2048):

        invalids = np.zeros(len(listMols), np.bool)
        arr = np.zeros((len(listMols), nBits))

        for i, mol in enumerate(listMols):
            if not mol:
                invalids[i] = True
                mol = Chem.MolFromSmiles("")
            res = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, nBits)
            DataStructs.ConvertToNumpyArray(desc, res)
            arr[i, :] = res

        return arr, invalids

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if not (mol is None):

            fps = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, 2048)
            DataStructs.ConvertToNumpyArray(desc, fps)
            fps = np.expand_dims(fps, axis=0)
            tox_probs = self.toxM.predict_proba(fps)[0]

            # here 0 is non toxic, so if the probability is low thats good, but we want a higher value for these cases
            p = 0
            count = 0
            for tox in tox_probs:
                if tox > 0.6:
                    p -= 1
                    count += 1
                else:
                    p += 1-tox

            if count > 2:
                f4 = 0
            elif count == 0:
                f4 = 1
            else:
                f4 = p/12

            res = f4
        else:
            res = self.worst_fitness
        return res

    def _get_fitness_batch(self, listMols):

        atomPairsArray, invalids = self._atomPairsDescriptors(listMols)
        tox_probs = self.toxM.predict_proba(atomPairsArray)

        # here 0 is non toxic, so if the probability is low thats good, but we want a higher value for these cases
        res = np.zeros(len(atomPairsArray))

        # Less than 3 endpoint over 0.6  => prob calculated
        #    each endpoint over 0.6 = penalty of -1. The rest are inverted and lower the penalty
        c = np.copy(tox_probs)
        c[c > 0.6] = 0.0
        penalty = (np.sum(tox_probs[np.sum(tox_probs > 0.6, axis=1) <= 2] > 0.6, axis=1)*-1.0) + ((12-np.sum(
            tox_probs[np.sum(tox_probs > 0.6, axis=1) <= 2] > 0.6, axis=1)) - np.sum(c[np.sum(tox_probs > 0.6, axis=1) <= 2], axis=1))
        res[np.sum(tox_probs > 0.6, axis=1) <= 2] = penalty / 12

        # No endpoint over 0.6 predicted toxicity => non-toxic
        res[np.sum(tox_probs > 0.6, axis=1) == 0] = 1.0

        # More than 2 endpoints over 0.6 => toxic
        res[np.sum(tox_probs > 0.6, axis=1) > 2] = 0.0

        # invalid molecules
        res[invalids] = self.worst_fitness

        return res

    def method_str(self):
        return "tox"


class simpleChain(EvaluationFunction):
    """ Filter simple chains """

    def __init__(self):
        super(simpleChain, self).__init__(maximize=True, worst_fitness=100.0)

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if mol:
            if len(set(Chem.MolToSmiles(mol))-set(['C', 'O', '=', '(', ')'])) == 0:
                return self.worst_fitness
            else:
                return -1.0
        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        candidate :  Candidate beeing evaluated
        """
        listScore = []
        for mol in listMols:
            if mol:
                if len(set(Chem.MolToSmiles(mol))-set(['C', 'O', '=', '(', ')'])) == 0:
                    listScore.append(self.worst_fitness)
                else:
                    listScore.append(-1.0)

            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "chains"


class similarityToInitial(EvaluationFunction):
    """ Filter not similar to starting molecules """

    def __init__(self, initial_population, threshold=0.4, constraint=True):
        super(similarityToInitial, self).__init__(
            maximize=True, worst_fitness=-100.0)

        self.init_fingerprints = [AllChem.GetMorganFingerprint(
            Chem.MolFromSmiles(ith_smi), 2) for ith_smi in initial_population]
        self.threshold = threshold
        self.constraint = constraint

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if mol:
            fp = AllChem.GetMorganFingerprint(mol, 2)
            similarities = DataStructs.BulkTanimotoSimilarity(
                fp, self.init_fingerprints)

            if not self.constraint:
                return max(similarities)

            elif max(similarities) >= self.threshold:
                return 0.0

        return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        listScores = []

        for mol in listMols:
            if mol:
                fp = AllChem.GetMorganFingerprint(mol, 2)
                similarities = DataStructs.BulkTanimotoSimilarity(
                    fp, self.init_fingerprints)

                if not self.constraint:
                    listScores.append(max(similarities))
                elif max(similarities) >= self.threshold:
                    # listScores.append(0.0)
                    listScores.append(200+max(similarities))
                else:
                    listScores.append(max(similarities)*100)
            else:
                listScores.append(self.worst_fitness)

        return listScores

    def method_str(self):
        return "similarity"


class constrained_PlogP_improvement(EvaluationFunction):
    """ Similarity to starting molecules """

    def __init__(self, initial_population):
        super(constrained_PlogP_improvement, self).__init__(
            maximize=True, worst_fitness=-100.0)

        self.initial_population = initial_population
        self.init_fingerprints = [AllChem.GetMorganFingerprint(
            Chem.MolFromSmiles(ith_smi), 2) for ith_smi in self.initial_population]
        self.score = AggregatedSum(
            [logP(), syntheticAccessibility(), numberLargeRings()], [1, -1, -1])

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if mol:
            fp = AllChem.GetMorganFingerprint(mol, 2)
            similarities = DataStructs.BulkTanimotoSimilarity(
                fp, self.init_fingerprints)

            closest_initial_smi = self.initial_population[similarities.index(
                max(similarities))]
            improvement = self.score(
                candidate, batched=False) - self.score(closest_initial_smi, batched=False)

            return improvement

        return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        listScores = []

        for mol in listMols:
            if mol:
                fp = AllChem.GetMorganFingerprint(mol, 2)
                similarities = DataStructs.BulkTanimotoSimilarity(
                    fp, self.init_fingerprints)

                closest_initial_mol = Chem.MolFromSmiles(
                    self.initial_population[similarities.index(max(similarities))])
                improvement = self.score([mol], batched=True)[
                    0] - self.score([closest_initial_mol], batched=True)[0]

                listScores.append(improvement)

            else:
                listScores.append(self.worst_fitness)

        return listScores

    def method_str(self):
        return "similarity"


class SweetnessPrediction(EvaluationFunction):
    """ Sweetness Prediction Evaluation Function
    """

    def __init__(self, configs):
        super(SweetnessPrediction, self).__init__(
            maximize=True, worst_fitness=0.0)
        self.config = configs
        self.m1, self.m2, self.m3 = loadSweetModels(self.config)

    def _atomPairsDescriptors(self, listMols, nBits=2048):

        invalids = np.zeros(len(listMols), np.bool)
        arr = np.zeros((len(listMols), nBits))

        for i, mol in enumerate(listMols):
            if mol is None:
                invalids[i] = True
                mol = Chem.MolFromSmiles("")
            res = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, nBits)
            DataStructs.ConvertToNumpyArray(desc, res)
            arr[i, :] = res

        return arr, invalids

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = Chem.MolFromSmiles(candidate)
        if not (mol is None):
            fps = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, 2048)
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


class NaturalProductScore(EvaluationFunction):
    """ Natural ProductScore Evaluation Function  """

    def __init__(self):
        super(NaturalProductScore, self).__init__(
            maximize=True, worst_fitness=0.0)
        self.np_model = loadNaturalLikenessModel()

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """
        mol = Chem.MolFromSmiles(candidate)
        if not (mol is None):
            np_score = self.np_model([mol])[0]

            # np_score values between -5 and 5, to normalize between 0-1 we sum 5 and divide by 10
            res = (np_score + 5) / 10
        else:
            res = self.worst_fitness
        return res

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScores = np.array(self.np_model(listMols))
        listScores = (listScores+5)/10
        return listScores

    def method_str(self):
        return "Natural Product Score"


class MolecularWeight(EvaluationFunction):
    """ Molecular Weight Evaluation Function """

    def __init__(self):
        super(MolecularWeight, self).__init__(maximize=True, worst_fitness=0.0)

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """
        # check if candidate is a rdkit mol
        if isinstance(candidate, Chem.rdchem.Mol):
            mol = candidate
        else:
            mol = Chem.MolFromSmiles(candidate)

        if mol:
            mol_weight = MolWt(mol)
            if 100 <= mol_weight <= 500:
                score = 1.0
            else:
                score = np.exp(-(mol_weight - 300)**2 / (2 * 100**2))
        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listWeights = []
        for mol in listMols:
            if mol:
                listWeights.append(self._get_fitness_single(mol))

            else:
                listWeights.append(self.worst_fitness)

        return listWeights

    def method_str(self):
        return "Molecular Weight"


class Stereoisomers(EvaluationFunction):
    """ Stereoisomer Count Evaluation Function """

    def __init__(self):
        super(Stereoisomers, self).__init__(maximize=True, worst_fitness=0.0)
        self.opt = StereoEnumerationOptions(unique=True)

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = Chem.MolFromSmiles(candidate)

        if mol:
            chiralCount = EnumerateStereoisomers.GetStereoisomerCount(
                mol, options=self.opt)
            if chiralCount < 5:
                score = 1                   # ]0;5[     -> 1
            else:
                # [5;+inf]  -> 1/ln(Count*100)
                score = 1.0 / np.log(chiralCount*100.0)

        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = np.zeros(len(listMols))
        listScore += self.worst_fitness

        for i, mol in enumerate(listMols):
            if mol:
                listScore[i] = EnumerateStereoisomers.GetStereoisomerCount(
                    mol, options=self.opt)

        # ]0;5[     -> 1
        listScore[listScore < 5] = 1.0
        # [5;+inf]  -> 1/ln(Count*100)
        listScore[listScore >= 5] = 1.0 / \
            np.log(listScore[listScore >= 5] * 100.0)

        return listScore

    def method_str(self):
        return "Stereoisomer count"


class SweetnessPredictionEnsemble(EvaluationFunction):
    """ Sweetness Prediction Evaluation Function
    """

    def __init__(self, configs):
        super(SweetnessPredictionEnsemble, self).__init__(
            maximize=True, worst_fitness=0.0)
        self.config = configs
        self.models_sciKit, self.models_keras = loadSweetLargeEnsemble(
            self.config)

    def _atomPairsDescriptors(self, listMols, nBits=2048):

        invalids = np.zeros(len(listMols), np.bool)
        arr = np.zeros((len(listMols), nBits))

        for i, mol in enumerate(listMols):
            if mol is None:
                invalids[i] = True
                mol = Chem.MolFromSmiles("")
            res = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, nBits)
            DataStructs.ConvertToNumpyArray(desc, res)
            arr[i, :] = res

        return arr, invalids

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = Chem.MolFromSmiles(candidate)
        if not (mol is None):
            fps = np.zeros((1,))
            desc = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, 2048)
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

        scores = np.zeros(
            (len(listMols), len(self.models_sciKit) + len(self.models_keras)))

        # Predict with models
        scores[:, :len(self.models_sciKit)] = np.array([self.models_sciKit[i].predict_proba(
            atomPairsArray)[:, 1] for i in range(len(self.models_sciKit))]).transpose()
        scores[:, len(self.models_sciKit):] = np.array([self.models_keras[i].predict(
            atomPairsArray) for i in range(len(self.models_keras))]).transpose()

        # Dismiss outliers
        scores = np.sort(scores, axis=-1)
        to_discard = int((len(self.models_sciKit) +
                         len(self.models_keras)) * 0.1)
        if to_discard > 0:
            discard_mask = np.zeros_like(scores)
            discard_mask[:, to_discard:-to_discard] = 1
            scores = scores[discard_mask.astype(
                np.bool)].reshape((scores.shape[0], -1))

        # Set mean as result
        scores_toRet = np.mean(scores, axis=1)

        # Apply threshold: any <0.4 == 0.0
        scores_toRet[np.any(scores <= 0.4, axis=1)] = 0.0

        # Penalize invalid molecules
        scores_toRet[invalids] = self.worst_fitness

        return scores_toRet

    def method_str(self):
        return "Sweetness Prediction"


class MolecularDocking(EvaluationFunction):
    """Molecular Docking"""

    def __init__(self):
        super(MolecularDocking, self).__init__(
            maximize=False, worst_fitness=0.0)

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        mol = Chem.MolFromSmiles(candidate)
        return self.calculateDockingScoreGNINA(mol)

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for mol in listMols:
            if mol:
                listScore.append(self.calculateDockingScoreGNINA(mol))
            else:
                listScore.append(self.worst_fitness)

        return listScore

    def get_score_from_file(self, file_path):
        score = 'NaN'
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                if line.startswith('> <minimizedAffinity>'):
                    score = lines[i+1].strip('\n')
                    break
        return score

    def calculateDockingScoreGNINA(self, candidate):
        '''Candidate is a Mol instance from Rdkit'''
        ROOT_DIR = os.path.dirname(__file__)

        try:
            with Timeout(900):
                Chem.rdmolfiles.SDWriter(
                    '{0}mol.sdf'.format(ROOT_DIR)).write(candidate)
                os.system(
                    'gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r2_front.txt -o {0}front.sdf --cnn_scoring none'.format(ROOT_DIR))
                os.system(
                    'gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r3_inside.txt -o {0}inside.sdf --cnn_scoring none'.format(ROOT_DIR))
                os.system(
                    'gnina -r {0}receptor_acevedo_obabel.pdbqt -l {0}mol.sdf --config {0}VINA_config_ht1r2_back.txt -o {0}back.sdf --cnn_scoring none'.format(ROOT_DIR))
                f_score = self.get_score_from_file(
                    '{0}front.sdf'.format(ROOT_DIR))
                i_score = self.get_score_from_file(
                    '{0}inside.sdf'.format(ROOT_DIR))
                b_score = self.get_score_from_file(
                    '{0}back.sdf'.format(ROOT_DIR))
                result = [float(f_score), float(i_score), float(b_score)]

                return min(result)

        except Timeout.Timeout:
            return self.worst_fitness

    def method_str(self):
        return "Molecular Docking"


class SweetnessPredictionNewEnsemble(EvaluationFunction):
    """ Sweetness Prediction Evaluation Function
    """

    def __init__(self, configs):
        super(SweetnessPredictionNewEnsemble, self).__init__(
            maximize=True, worst_fitness=0.0)
        self.config = configs

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = list(candidate)

        return self._get_predictions(mol)

    def _get_fitness_batch(self, listMols):

        molecules = [Chem.MolToSmiles(mol) for mol in listMols]
        scores = self._get_predictions(molecules)

        return scores

    def _get_predictions(self, listMols):

        data_smiles = {'SMILES': listMols, 'gpu': '1'}

        # before using this function, create a pod and run the classification container
        scores = requests.post(
            'http://localhost:5000/predict', json=data_smiles)
        final_scores = np.array(scores.json())
        final_scores[final_scores < 0.0] = 0.0

        return final_scores

    def method_str(self):
        return "Sweetness Prediction"


class DockingTartarus(EvaluationFunction):
    """Molecular Docking"""

    def __init__(self, obabel_path="auto", receptor=None, threads=None, **kwargs):
        super(DockingTartarus, self).__init__(
            maximize=False, worst_fitness=10**4)

        # Auto-detect obabel path if not explicitly provided
        self.obabel_path = self._auto_detect_obabel_path(obabel_path)
        self.receptor = receptor
        self.threads = threads

        self.docking_methods = {"4lde": run_docking_4lde,
                                "6y2f": run_docking_6y2f,
                                "1syh": run_docking_1syh}

    def _auto_detect_obabel_path(self, provided_path):
        """
        Cross-platform automatic detection of obabel path

        Args:
            provided_path: User-provided path or "auto" for auto-detection

        Returns:
            str: Valid obabel path or None if not found
        """
        import shutil
        import warnings
        import platform

        # If user provided explicit path, validate it
        if provided_path != "auto" and provided_path:
            if self._test_obabel_path(provided_path):
                print(f"✅ Using provided obabel path: '{provided_path}'")
                return provided_path
            else:
                print(
                    f"⚠️  WARNING: Provided obabel path '{provided_path}' is not valid")
                print(f"🔍 Falling back to auto-detection...")

        print(f"🔍 Auto-detecting obabel path on {platform.system()}...")

        # Strategy 1: Search in system PATH (cross-platform)
        obabel_in_path = shutil.which("obabel")
        if obabel_in_path and self._test_obabel_path(obabel_in_path):
            print(f"✅ Found obabel in system PATH: '{obabel_in_path}'")
            return obabel_in_path

        # Strategy 2: Search common conda environments
        potential_paths = self._get_common_obabel_paths()

        for path in potential_paths:
            if self._test_obabel_path(path):
                print(f"✅ Found obabel at: '{path}'")
                return path

        # Strategy 3: Failed to find obabel
        print(f"❌ ERROR: Could not find a working obabel installation")
        print(
            f"📋 Docking will fail - all molecules will get worst_fitness ({self.worst_fitness})")
        self._print_installation_help()
        warnings.warn(
            "obabel not found - docking evaluations will fail", UserWarning)
        return None

    def _get_common_obabel_paths(self):
        """Get list of common obabel installation paths (cross-platform)"""
        import platform
        import os
        from pathlib import Path

        paths = []
        system = platform.system().lower()

        # Get user home directory (cross-platform)
        home = Path.home()

        if system == "linux" or system == "darwin":  # Linux or macOS
            # Common conda/miniconda paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("/opt/miniconda3"),
                Path("/opt/anaconda3"),
                Path("/usr/local/miniconda3"),
                Path("/usr/local/anaconda3")
            ]

            # Common environment names
            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        obabel_path = base / "envs" / env / "bin" / "obabel"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))

                    # Also check base environment
                    base_obabel = base / "bin" / "obabel"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

            # System package manager paths
            system_paths = [
                "/usr/bin/obabel",
                "/usr/local/bin/obabel",
                "/opt/local/bin/obabel"  # MacPorts on macOS
            ]
            paths.extend([p for p in system_paths if Path(p).exists()])

        elif system == "windows":
            # Windows paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("C:/miniconda3"),
                Path("C:/anaconda3"),
                Path("C:/ProgramData/miniconda3"),
                Path("C:/ProgramData/anaconda3")
            ]

            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        # Windows uses Scripts instead of bin
                        obabel_path = base / "envs" / env / "Scripts" / "obabel.exe"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))
                        # Also try Library/bin (some Windows installations)
                        obabel_path2 = base / "envs" / env / "Library" / "bin" / "obabel.exe"
                        if obabel_path2.exists():
                            paths.append(str(obabel_path2))

                    # Base environment
                    base_obabel = base / "Scripts" / "obabel.exe"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

        return paths

    def _test_obabel_path(self, path):
        """Test if obabel path is valid and working"""
        if not path or not os.path.exists(path):
            return False

        if not os.access(path, os.X_OK):
            return False

        # Test if obabel can run (check for library dependencies)
        try:
            result = subprocess.run([path, "--help"],
                                    capture_output=True, timeout=10,
                                    )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError, PermissionError):
            return False

    def _print_installation_help(self):
        """Print platform-specific installation instructions"""
        import platform

        system = platform.system().lower()
        print(f"\n🔧 Installation instructions for {platform.system()}:")

        if system == "linux" or system == "darwin":
            print(f"   conda install -c openbabel openbabel")
            print(f"   # OR")
            if system == "linux":
                print(f"   sudo apt-get install openbabel  # Ubuntu/Debian")
                print(f"   sudo yum install openbabel      # CentOS/RHEL")
            else:  # macOS
                print(f"   brew install open-babel         # Homebrew")
                print(f"   sudo port install openbabel     # MacPorts")

        elif system == "windows":
            print(f"   conda install -c openbabel openbabel")
            print(
                f"   # OR download from: http://openbabel.org/wiki/Category:Installation")

        print(f"🔧 Or specify explicit path in config:")
        print(f'   "obabel_path": "/path/to/your/obabel"')

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        if Chem.MolFromSmiles(candidate):
            return self.calculateDockingScoreTartarus(candidate)
        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = []
        for i, mol in enumerate(listMols, start=1):
            if mol:
                mol = Chem.MolToSmiles(mol)
                print(
                    f'\rDocking Molecule {i}/{len(listMols)}', end='', flush=True)
                listScore.append(self.calculateDockingScoreTartarus(mol))
            else:
                listScore.append(self.worst_fitness)

        print()  # Print newline when batch is complete
        return listScore

    def calculateDockingScoreTartarus(self, candidate):
        try:
            output_filename = generate_unique_file_name('lig', 'pdbqt')
            out_location = generate_unique_file_name('pose', 'pdbqt')
            current_script_directory = os.path.dirname(
                os.path.abspath(__file__))
            output_filename = current_script_directory + \
                '/tartarus/generated_poses/' + output_filename
            out_location = current_script_directory + \
                '/tartarus/generated_poses/' + out_location
            cmd = [self.obabel_path, "-ismi", "-:" +
                   candidate, "-O", output_filename, "--gen3d"]
            subprocess.run(
                cmd, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            lig_energy = check_energy(output_filename)

            lig_location = output_filename

            i = 0
            # print('energy:', lig_energy)
            if lig_energy < 10000:
                if self.receptor in self.docking_methods:
                    score = self.docking_methods[self.receptor](
                        lig_location, out_location, method='qvina', threads=self.threads)
                else:
                    print(
                        f"No docking method available for receptor: {self.receptor}")
            else:
                i += 1
                os.system(
                    'rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
                return 10**4

            os.system(
                'rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
            return score

        except Exception as e:
            os.system(
                'rm -f {} {} 2>/dev/null'.format(output_filename, out_location))
            return 10**4

    def method_str(self):
        return "Docking Tartarus"


class DockingTartarusScore(EvaluationFunction):
    """Docking using perform_calc_single logic, compatible with evolutionary pipeline."""

    def __init__(self, obabel_path="auto", receptor="4lde", docking_program="qvina", threads=None):
        super(DockingTartarusScore, self).__init__(
            maximize=False, worst_fitness=10**4)

        # Auto-detect obabel path if not explicitly provided
        self.obabel_path = self._auto_detect_obabel_path(obabel_path)
        self.receptor = receptor
        self.docking_program = docking_program
        self.threads = threads  # threads optional, depends on docking function

    def _auto_detect_obabel_path(self, provided_path):
        """
        Cross-platform automatic detection of obabel path

        Args:
            provided_path: User-provided path or "auto" for auto-detection

        Returns:
            str: Valid obabel path or None if not found
        """
        import shutil
        import warnings
        import platform

        # If user provided explicit path, validate it
        if provided_path != "auto" and provided_path:
            if self._test_obabel_path(provided_path):
                print(f"✅ Using provided obabel path: '{provided_path}'")
                return provided_path
            else:
                print(
                    f"⚠️  WARNING: Provided obabel path '{provided_path}' is not valid")
                print(f"🔍 Falling back to auto-detection...")

        print(f"🔍 Auto-detecting obabel path on {platform.system()}...")

        # Strategy 1: Search in system PATH (cross-platform)
        obabel_in_path = shutil.which("obabel")
        if obabel_in_path and self._test_obabel_path(obabel_in_path):
            print(f"✅ Found obabel in system PATH: '{obabel_in_path}'")
            return obabel_in_path

        # Strategy 2: Search common conda environments
        potential_paths = self._get_common_obabel_paths()

        for path in potential_paths:
            if self._test_obabel_path(path):
                print(f"✅ Found obabel at: '{path}'")
                return path

        # Strategy 3: Failed to find obabel
        print(f"❌ ERROR: Could not find a working obabel installation")
        print(
            f"📋 Docking will fail - all molecules will get worst_fitness ({self.worst_fitness})")
        self._print_installation_help()
        warnings.warn(
            "obabel not found - docking evaluations will fail", UserWarning)
        return None

    def _get_common_obabel_paths(self):
        """Get list of common obabel installation paths (cross-platform)"""
        import platform
        import os
        from pathlib import Path

        paths = []
        system = platform.system().lower()

        # Get user home directory (cross-platform)
        home = Path.home()

        if system == "linux" or system == "darwin":  # Linux or macOS
            # Common conda/miniconda paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("/opt/miniconda3"),
                Path("/opt/anaconda3"),
                Path("/usr/local/miniconda3"),
                Path("/usr/local/anaconda3")
            ]

            # Common environment names
            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        obabel_path = base / "envs" / env / "bin" / "obabel"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))

                    # Also check base environment
                    base_obabel = base / "bin" / "obabel"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

            # System package manager paths
            system_paths = [
                "/usr/bin/obabel",
                "/usr/local/bin/obabel",
                "/opt/local/bin/obabel"  # MacPorts on macOS
            ]
            paths.extend([p for p in system_paths if Path(p).exists()])

        elif system == "windows":
            # Windows paths
            conda_bases = [
                home / "miniconda3",
                home / "anaconda3",
                Path("C:/miniconda3"),
                Path("C:/anaconda3"),
                Path("C:/ProgramData/miniconda3"),
                Path("C:/ProgramData/anaconda3")
            ]

            env_names = ["base", "openbabel", "tartarus", "gen_new", "molgen"]

            for base in conda_bases:
                if base.exists():
                    for env in env_names:
                        # Windows uses Scripts instead of bin
                        obabel_path = base / "envs" / env / "Scripts" / "obabel.exe"
                        if obabel_path.exists():
                            paths.append(str(obabel_path))
                        # Also try Library/bin (some Windows installations)
                        obabel_path2 = base / "envs" / env / "Library" / "bin" / "obabel.exe"
                        if obabel_path2.exists():
                            paths.append(str(obabel_path2))

                    # Base environment
                    base_obabel = base / "Scripts" / "obabel.exe"
                    if base_obabel.exists():
                        paths.append(str(base_obabel))

        return paths

    def _test_obabel_path(self, path):
        """Test if obabel path is valid and working"""
        if not path or not os.path.exists(path):
            return False

        if not os.access(path, os.X_OK):
            return False

        # Test if obabel can run (check for library dependencies)
        try:
            result = subprocess.run([path, "--help"],
                                    capture_output=True, timeout=10,
                                    )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError, PermissionError):
            return False

    def _print_installation_help(self):
        """Print platform-specific installation instructions"""
        import platform

        system = platform.system().lower()
        print(f"\n🔧 Installation instructions for {platform.system()}:")

        if system == "linux" or system == "darwin":
            print(f"   conda install -c openbabel openbabel")
            print(f"   # OR")
            if system == "linux":
                print(f"   sudo apt-get install openbabel  # Ubuntu/Debian")
                print(f"   sudo yum install openbabel      # CentOS/RHEL")
            else:  # macOS
                print(f"   brew install open-babel         # Homebrew")
                print(f"   sudo port install openbabel     # MacPorts")

        elif system == "windows":
            print(f"   conda install -c openbabel openbabel")
            print(
                f"   # OR download from: http://openbabel.org/wiki/Category:Installation")

        print(f"🔧 Or specify explicit path in config:")
        print(f'   "obabel_path": "/path/to/your/obabel"')

    def _get_fitness_single(self, candidate):
        """
        candidate : SMILES string
        """
        if Chem.MolFromSmiles(candidate):
            return self.calculateDockingScore(candidate)
        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        scores = []
        for i, mol in enumerate(listMols, start=1):
            if mol:
                smiles = Chem.MolToSmiles(mol)
                print(f'\rMolecule {i}/{len(listMols)}', end='', flush=True)
                score = self.calculateDockingScore(smiles)
                scores.append(score)
            else:
                scores.append(self.worst_fitness)

        print()  # Print newline when batch is complete
        return scores

    def calculateDockingScore(self, smiles):
        """
        Mimics perform_calc_single logic but encapsulated in a class.
        """
        try:
            passed, status = process_molecule(smiles)
            if status == 'Fail':
                return self.worst_fitness

            output_filename = generate_unique_file_name('lig', 'pdbqt')
            out_location = generate_unique_file_name('pose', 'pdbqt')

            cmd = [self.obabel_path, "-ismi", "-:" +
                   smiles, "-O", output_filename, "--gen3d"]
            subprocess.run(
                cmd, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            lig_energy = check_energy(output_filename)
            if lig_energy >= 10000:
                os.system(
                    f"rm -f {output_filename} {out_location} 2>/dev/null")
                return self.worst_fitness

            if self.receptor == "1syh":
                score = run_docking_1syh(
                    output_filename, out_location, method=self.docking_program, threads=self.threads)
            elif self.receptor == "4lde":
                score = run_docking_4lde(
                    output_filename, out_location, method=self.docking_program, threads=self.threads)
            elif self.receptor == "6y2f":
                score = run_docking_6y2f(
                    output_filename, out_location, method=self.docking_program, threads=self.threads)
            else:
                print(f"Unknown receptor: {self.receptor}")
                score = self.worst_fitness

            os.system(f"rm -f {output_filename} {out_location} 2>/dev/null")
            return score

        except Exception as e:
            os.system(f"rm -f {output_filename} {out_location} 2>/dev/null")
            return self.worst_fitness

    def method_str(self):
        return f"Docking Tartarus (perform_calc_single logic) with {self.receptor}"


if __name__ == "__main__":
    """
    import keras.backend as K
    from keras.losses import binary_crossentropy
    from keras.models import model_from_json, load_model

    import os

    ROOT_DIR = os.path.dirname(__file__)

    import os
    import random
    import numpy as np
    import tensorflow as tf

    sys.path.append( "/home/tiago/Desktop/Tese/sweetea/sweetea/" )

    from predictiveModels.npModel import natural_product_score

    def loadSweetModels(config):
        #SVM
        SVM = pickle.load(open(config["svmSweet"], 'rb'))
        #RF
        RF = pickle.load(open(config["rfSweet"], 'rb'))
        #DNN
        DNN = load_model(config["dnnSweet"])
        DNN.compile(loss='binary_crossentropy',
                    optimizer='adam',
                    metrics=['accuracy'])
        return SVM, RF, DNN

    def build_masked_loss(loss_function):
        def masked_loss_function(y_true, y_pred):
            mask = K.cast(K.not_equal(y_true, -1), K.floatx())
            return loss_function(y_true*mask, y_pred*mask)
        return masked_loss_function

    def loadToxicityModels(config):

        jsonFile = open(config["toxModelJsonPath"], 'r')
        loadedModelJson = jsonFile.read()
        jsonFile.close()
        loadedModel = model_from_json(loadedModelJson)
        # load weights into new model
        loadedModel.load_weights(config["toxModelWeightsPath"])
        loadedModel.compile(optimizer='adam', loss=build_masked_loss(binary_crossentropy), metrics = ['accuracy'])   
        return loadedModel   


    def loadNaturalLikenessModel():
        model = natural_product_score.readNPModel()
        return lambda suppl: natural_product_score.processMols(model, suppl)    
    """

    # import os
    # ######################################
    # ##         PUT IN LINE 3            ##
    # ## sys.path.append( "/sweetea/" )   ##
    # ######################################

    # listSMILES =["CCCc1ccc(I)cc1C1CCC-c1",
    #             "CC(C)CCCCCc1ccc(Cl)nc1",
    #             "CCCc1ccc(Cl)cc1CCCCOC",
    #             "Cc1ccccc1CCCC1CCC1CCc1nncs1",
    #             "Cc1ccccc1CCCC1(COC1)CCc1nnn1",
    #             "CCCCCCCCC(CCCC212CCCnC1COC)c122csss1",
    #             "Cc1ccccc1-c1cccc(NC(=O)Nc2cccc(N3CC(=O)c4cc5ccccc5cc4C3=O)c2)c1SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS",
    #             "C1CCCCCCC1CC(CC2=CC=CC=C2)C",
    #             "C1CCCCCCC1CC(CC2=CC=CC(=C2)C3CCCCCCC3)C",
    #             "CCCCCCCCCCCCCOCCCCCCOCCCC",
    #             "CSc1ccc(NCc2cc(Cl)cc(CCc3ccc(C)cc3Cl)c2)c(C)c1"]

    # listMols = [Chem.MolFromSmiles(smi) for smi in listSMILES]

    # configs = {	"svmSweet":"/home/tiago/Desktop/Tese/sweetea/sweetea/predictiveModels/modelSVM.sav",
    #             "rfSweet":"/home/tiago/Desktop/Tese/sweetea/sweetea/predictiveModels/modelRF.sav",
    #             "dnnSweet":"/home/tiago/Desktop/Tese/sweetea/sweetea/predictiveModels/modelDNN.h5",
    #             "toxModelWeightsPath": "/home/tiago/Desktop/Tese/sweetea/sweetea/predictiveModels/tox21MultiDNNModel/modelMultiDNN_weights.h5",
    #             "toxModelJsonPath": "/home/tiago/Desktop/Tese/sweetea/sweetea/predictiveModels/tox21MultiDNNModel/model.json",
    #             "ensembleSweet":"/sweetea/predictiveModels/sweetEnsemble/",
    #             "basePath":""}

    # sweetPred = SweetnessPredictionEnsemble(configs)

    # batch = sweetPred._get_fitness_batch(listMols)

    # single = []
    # for smi in listSMILES: single.append(sweetPred._get_fitness_single(smi))

    # single = np.array(single)

    # from optimization.run_classification import get_probs
    # oriImplemetation = get_probs(listMols, configs["ensembleSweet"])

    # print(batch)
    # print()
    # print(single)
    # print()
    # print(oriImplemetation)
    # print()
    # print(batch==single)


class TartarusFilter(EvaluationFunction):
    """
    Evaluation function that rewards molecules for passing Tartarus filtering criteria.
    This includes Lipinski's rule of five, PAINS filtering, synthetic accessibility,
    QED score, and various structural constraints.
    """

    def __init__(self, maximize=True, worst_fitness=0.0):
        """
        Initialize TartarusFilter evaluation function.

        Args:
            maximize (bool): Whether to maximize (True) or minimize (False) the fitness
            worst_fitness (float): Worst possible fitness value
        """
        self.maximize = maximize
        self.worst_fitness = worst_fitness

    def method_str(self):
        return "TartarusFilter"

    def _get_fitness_single(self, smi):
        """
        Calculate filter-passing score for a single molecule.
        Returns a score from 0.0 (fails all filters) to 1.0 (passes all filters).
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, QED
            from rdkit.Chem.Crippen import MolLogP
            from rdkit.Chem.Descriptors import ExactMolWt
            from rdkit.Chem.Lipinski import NumHAcceptors, NumHDonors
            import pandas as pd
            import os

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return self.worst_fitness

            score = 0.0
            # Total number of checks (Lipinski=4, RotBonds=1, TPSA=1, Charge/Radicals=1)
            max_score = 7.0

            # 1. Lipinski's Rule of Five (4 checks)
            try:
                if MolLogP(mol) <= 5:
                    score += 1.0
                if NumHAcceptors(mol) <= 10:
                    score += 1.0
                if NumHDonors(mol) <= 5:
                    score += 1.0
                if 100 <= ExactMolWt(mol) <= 500:
                    score += 1.0
            except:
                pass
            #     pass

            # 4. Rotatable bonds check (<= 10)
            try:
                if Descriptors.NumRotatableBonds(mol) <= 10:
                    score += 1.0
            except:
                pass

            # 5. TPSA check (<= 140)
            try:
                if Descriptors.TPSA(mol) <= 140:
                    score += 1.0
            except:
                pass

            # 6. No charged molecules and no radicals
            try:
                import rdkit.Chem.rdmolops as rdcmo
                import rdkit.Chem.Descriptors as rdcd
                if rdcmo.GetFormalCharge(mol) == 0 and rdcd.NumRadicalElectrons(mol) == 0:
                    score += 1.0
            except:
                pass

            # Normalize score to 0-1 range
            normalized_score = score / max_score

            return normalized_score if self.maximize else (1.0 - normalized_score)

        except Exception as e:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        Calculate filter-passing score for a batch of molecules.
        """
        listScore = []
        for mol in listMols:
            if mol:
                try:
                    smi = Chem.MolToSmiles(mol)
                    listScore.append(self._get_fitness_single(smi))
                except:
                    listScore.append(self.worst_fitness)
            else:
                listScore.append(self.worst_fitness)

        return listScore
