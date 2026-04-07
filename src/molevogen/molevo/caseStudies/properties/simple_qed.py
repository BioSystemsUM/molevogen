"""
Simple QED optimization case study.
"""

import numpy as np
import pandas as pd

from molevogen.molevo.caseStudies.case_study import caseStudy
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation import QED


class caseSimpleQED(caseStudy):
    def __init__(self, configs):
        super(caseSimpleQED, self).__init__(configs)
        self.name = "caseSimpleQED"
        self.resNames = "\tQED\tSMILES\n"

    def objective(self, configInsi, multiObjective=False):
        """ QED """
        f1 = QED()
        problem = chemicalProblem([f1], configs=configInsi)

        objectiveFuncNames = "QED"
        objectiveFunctions = [f1]
        print("\nObjective: QED Single-objective")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        self.bestScores = []
        self.bestSMILES = []
        for i in range(self.configs.repeats):
            df = pd.read_csv(
                self.results[i], sep=";", header=0, index_col=False)

            self.bestScores.append([np.max(df["QED"])])
            self.bestSMILES.append(
                df[df["QED"] == np.max(df["QED"])]["SMILES"].values[0])
