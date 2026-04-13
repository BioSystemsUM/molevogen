"""
Constrained Penalized logP case study.
"""

from molevogen.molevo.caseStudies.case_study import caseStudy
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation import (
    constrained_PlogP_improvement, similarityToInitial,
    logP, syntheticAccessibility, numberLargeRings
)

from molevogen.deepmolgen import smUtils


class caseConstrainedPlogP(caseStudy):
    def __init__(self, configs):
        super(caseConstrainedPlogP, self).__init__(configs)
        self.name = "caseConstrainedPlogP"
        self.threshold = configs.get("threshold", 0.4)
        self.resNames = "\timprovement\tsim\tlogP\tSA\tlargeRings\tSMILES\n"

        # Load initial population from file
        self.initialPopulation = smUtils.readSmilesFile(
            configs["init_pop_path"])

    def objective(self, configInsi, multiObjective=False, initialPopulation=None, threshold=None):
        """ Constrained Penalized logP improvement """
        if initialPopulation is None:
            initialPopulation = self.initialPopulation
        if threshold is None:
            threshold = self.threshold

        f1 = constrained_PlogP_improvement(initialPopulation)
        f2 = similarityToInitial(
            initialPopulation, threshold=threshold, constraint=True)
        f3 = logP()
        f4 = syntheticAccessibility()
        f5 = numberLargeRings()

        problem = chemicalProblem([f1, f2, f3, f4, f5], configs=configInsi)

        objectiveFuncNames = "improvement;sim;logP;SA;largeRings"
        objectiveFunctions = [f1, f2, f3, f4, f5]

        print("\nObjective: Constrained PlogP improvement",
              "Multi-objective" if multiObjective else "Single-objective")

        return problem, objectiveFuncNames, objectiveFunctions
