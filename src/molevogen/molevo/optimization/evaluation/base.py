from abc import ABC, abstractmethod
from functools import reduce
import numpy as np


class EvaluationFunction(ABC):
    """
    This abstract class should be extended by all evaluation functions.

    """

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
        return ""

    def short_str(self):
        return self.method_str()

    def __str__(self):
        return self.method_str()

    def __call__(self, candidate, batched):
        return self.get_fitness(candidate, batched)


class DummiEvalFunction(EvaluationFunction):

    def __init__(self):
        super().__init__(maximize=True, worst_fitness=-1.0)

    def _get_fitness_single(self, candidate):
        return sum(candidate) / len(candidate)

    def _get_fitness_batch(self, listMols):
        return [self._get_fitness_single(m) for m in listMols]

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
        self._last_component_scores = np.array([res])
        return np.dot(res, self.tradeoffs)

    def _get_fitness_batch(self, listMols):

        evals = []
        for f in self.fevaluation:
            evals.append(f._get_fitness_batch(listMols))
        evals = np.transpose(np.array(evals))
        self._last_component_scores = evals  # (N, num_components)
        res = np.dot(evals, self.tradeoffs)
        return res

    def method_str(self):
        return "Aggregated Sum = " + reduce(lambda a, b: a+" "+b, [f.method_str() for f in self.fevaluation], "")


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
