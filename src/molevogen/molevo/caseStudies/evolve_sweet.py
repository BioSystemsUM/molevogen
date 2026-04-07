"""
Evolve sweet molecules case study.
"""

import random
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from rdkit import DataStructs

from molevogen.deepmolgen import smUtils
from .case_study import caseStudy

from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation import (
    NaturalProductScore, MolecularWeight, numberLargeRings,
    Stereoisomers, logP, ToxicityPrediction, AggregatedSum,
    SweetnessPredictionNewEnsemble
)

from molevogen.molevo.utils.loadModels import save_config_to_json


class evolveSweet(caseStudy):
    def __init__(self, configs):
        super(evolveSweet, self).__init__(configs)
        self.name = "evolveSweet"
        self.resNames = "\tSMILES\tprobSweet\tNP\tMW\tlargeRing\tlogP\tnonTox\n"

    def objective(self, configInsi, multiObjective=True):
        """ probSweet + NP  + MolQuality( inrangeMW - largeRing + ChiralCount - logP ) + nonTox"""

        # f1 = SweetnessPrediction(configInsi)
        # f1 = SweetnessPredictionEnsemble(configInsi)
        f1 = SweetnessPredictionNewEnsemble(configInsi)
        # f2 = MolecularDocking()
        f2 = NaturalProductScore()
        # f2 = ToxicityPrediction(configInsi)
        # f3 = thresholding( NaturalProductScore(), threshold=0.6, over=True )

        f3_1 = MolecularWeight()
        f3_2 = numberLargeRings()
        # f4_3 = thresholding(syntheticAccessibility(), threshold=5.0, over=False )
        f3_3 = Stereoisomers()
        f3_4 = logP(maximize=False, worst_fitness=30.0)
        f3_5 = ToxicityPrediction(configInsi)

        f3 = AggregatedSum([f3_1, f3_2, f3_3, f3_4, f3_5],
                           [1, -1/14, 1, -1/25, 2])

        if not multiObjective:
            f6 = AggregatedSum([f1, f2, f3], [1, 1, 1])
            problem = chemicalProblem([f6], configs=configInsi)
        else:
            problem = chemicalProblem([f1, f2, f3], configs=configInsi)
            # problem = chemicalProblem([f1, f4], configs=configInsi)

        objectiveFuncNames = "probSweet;NP;MW;largeRing;logP;nonTox"
        objectiveFunctions = [f1, f2, f3_1, f3_2, f3_4, f3_5]

        print("\nObjective: sweetness + NP - logP + MolQuality + nonTox ",
              "Multi-objective" if multiObjective else "Single-objective")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        results_list = []
        for i in range(self.configs["repeats"]):
            part = pd.read_csv(
                self.results[i], sep=";", header=0, index_col=False)
            # mask = (part.to_numpy()[:,1:-2]>=[0.6,1.0,0.5,1.0])
            # mask = np.hstack( (mask, part.to_numpy()[:,-2:]<=[0.0, 5.0]) )
            # mask = mask.sum(axis=1)==6
            # mask = (part.to_numpy()[:,1:]>=[0.1,0.0,0.1,-6]).sum(axis=1)==4
            # part = part[mask]
            results_list.append(part)

        self.filteredResults = pd.concat(results_list, ignore_index=True)

    def computeMetrics(self):

        listSMILES = self.filteredResults["SMILES"].to_list()
        if len(listSMILES) > 1024:
            listSMILES = random.sample(listSMILES, 1024)
        all_fingerprints = smUtils.SMILEStoFingerprints(listSMILES)

        all_sims = np.zeros((len(all_fingerprints), len(all_fingerprints)))
        for i, fps_1 in enumerate(all_fingerprints[:-1]):
            all_sims[i, i+1:] = DataStructs.BulkTanimotoSimilarity(
                fps_1, all_fingerprints[i+1:])
            all_sims[:, i] = all_sims[i, :]

        if len(all_sims) > 0:
            binss = [x/1000 for x in range(25, 1000, 50)]
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(20, 10))
            fig.subplots_adjust(top=0.995, bottom=0.07,
                                left=0.045, right=0.99, hspace=0.0, wspace=0.0)
            ax.hist(np.max(all_sims, axis=0), rwidth=0.7, bins=binss)
            ax.set_xticks(binss)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontsize(15)

            plt.savefig(
                self.configs["basePath"] + self.configs["resultsPath"] + "nearestNeighbourSimilarity.jpg")

    def saveResults(self):
        self.filteredResults.to_csv(
            self.configs["resultsPath"]+"allFiltered.csv", sep=";")
        save_config_to_json(
            self.configs, self.configs["resultsPath"]+"configs.json")
