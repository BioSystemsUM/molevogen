"""
Penalized DRD2 case study.
"""

import numpy as np
import pandas as pd

from molevogen.molevo.caseStudies.case_study import caseStudy
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation import (
    drd2Activity, QED, ToxicityPrediction, AggregatedSum
)


class casePenalizedDRD2(caseStudy):
    def __init__(self, configs):
        super(casePenalizedDRD2, self).__init__(configs)
        self.name = "casePenalizedDRD2"
        self.resNames = "\tscore\tDRD2\tQED\tnonTox\tSMILES\n"

    def objective(self, configInsi, multiObjective=False):
        """ DRD2 + QED + NON-toxicity """
        f1 = drd2Activity(configInsi)
        f2 = QED()
        f3 = ToxicityPrediction(configInsi)
        if not multiObjective:
            f4 = AggregatedSum([f1, f2, f3], [1, 1, 1])
            problem = chemicalProblem([f4], configs=configInsi)
        else:
            problem = chemicalProblem([f1, f2, f3], configs=configInsi)
        objectiveFuncNames = "DRD2;QED;TOX"
        objectiveFunctions = [f1, f2, f3]
        print("\nObjective: DRD2 + QED + NON-toxicity",
              "Multi-objective" if multiObjective else "Single-objective")
        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        self.bestScores = []
        self.bestSMILES = []
        for i in range(self.configs.repeats):
            df = pd.read_csv(
                self.results[i], sep=";", header=0, index_col=False)
            df["score"] = df["DRD2"]+df["QED"]+df["TOX"]

            self.bestScores.append([np.max(df["score"]), np.max(
                df["DRD2"]), np.max(df["QED"]), np.max(df["TOX"])])
            self.bestSMILES.append(
                df[df["score"] == np.max(df["score"])]["SMILES"].values[0])


class casePenalizedDRD2_Multi(casePenalizedDRD2):
    def __init__(self, configs):
        super(casePenalizedDRD2_Multi, self).__init__(configs)
        self.objective = (
            lambda configInsi, multiObjective=False: super(
                casePenalizedDRD2_Multi, self
            ).objective(configInsi, multiObjective=True)
        )
        self.name = "casePenalizedDRD2_Multi"
