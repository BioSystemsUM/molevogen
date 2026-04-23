"""
Constrained one-at-a-time Penalized logP case study.
"""

import os
import numpy as np
from datetime import datetime

from molevogen.deepmolgen import smUtils
from .constrained_plogp import caseConstrainedPlogP
from molevogen.molevo.ea_utils import run_EA_pipeline


class caseConstOneAtTimePlogP(caseConstrainedPlogP):
    def __init__(self, configs):
        super(caseConstOneAtTimePlogP, self).__init__(configs)
        self.name = "caseConstOneAtTimePlogP"
        self.multiObjective = False

    def repeatOptimization(self):
        # Repeat optimization the defined number of times
        self.results = []
        startTime = self.configs["time"]
        oriResPath = self.configs.resultsPath
        oriIniPath = self.configs.init_pop_path
        self.configs.init_pop_path = self.configs.resultsPath + "temp.smi"

        for i in range(self.configs.repeats):
            self.configs.resultsPath = self.configs.resultsPath + \
                "rep" + str(i) + "/"
            os.system('mkdir ' + self.configs["resultsPath"])

            for startSmi in self.initialPopulation:
                smUtils.writeSmilesFile(self.configs.init_pop_path, [
                                        startSmi]*(self.configs.init_pop_size//2))
                self.configs["time"] = datetime.now().strftime(
                    '%m-%d_%H-%M-%S')
                self.objective = (
                    lambda configInsi, multiObjective=False, initialPopulation=None, threshold=None:
                    super(caseConstOneAtTimePlogP, self).objective(
                        configInsi,
                        multiObjective=self.multiObjective,
                        initialPopulation=[startSmi],
                        threshold=self.threshold,
                    )
                )
                destFile = run_EA_pipeline(self.configs, self.objective)
                self.results.append(destFile)
            self.configs.resultsPath = oriResPath

        os.system('rm -f ' + self.configs.init_pop_path + ' 2>/dev/null')
        self.configs["time"] = startTime
        self.configs.init_pop_path = oriIniPath

    def parseResults(self):
        import pandas as pd
        self.bestScores = [[] for _ in range(len(self.initialPopulation))]
        self.bestSMILES = [[] for _ in range(len(self.initialPopulation))]
        for i in range(self.configs.repeats):
            for j in range(len(self.initialPopulation)):
                df = pd.read_csv(
                    self.results[j+(i*len(self.initialPopulation))], sep=";", header=0, index_col=False)
                df["score"] = df["logP"]-df["SA"]-df["largeRings"]
                df = df[df["sim"] >= self.threshold]

                if len(df) == 0 or np.max(df["improvement"]) < 0.0:
                    self.bestScores[j].append((0, 1.0))
                    self.bestSMILES[j].append(self.initialPopulation[j])
                else:
                    self.bestScores[j].append((np.max(df["improvement"]), df[df["improvement"] == np.max(
                        df["improvement"])]["sim"].values[0]))
                    self.bestSMILES[j].append(
                        df[df["improvement"] == np.max(df["improvement"])]["SMILES"].values[0])

        for j in range(len(self.initialPopulation)):
            bestScore = max(self.bestScores[j], key=lambda x: x[0])
            bestSMILE = self.bestSMILES[j][self.bestScores[j].index(bestScore)]

            self.bestScores[j] = bestScore
            self.bestSMILES[j] = bestSMILE


class caseConstOneAtTimePlogP_Multi(caseConstOneAtTimePlogP):
    def __init__(self, configs):
        super(caseConstOneAtTimePlogP_Multi, self).__init__(configs)
        self.name = "caseConstOneAtTimePlogP_Multi"
        self.multiObjective = True
