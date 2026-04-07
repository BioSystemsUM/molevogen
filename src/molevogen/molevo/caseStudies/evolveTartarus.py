from .case_study import caseStudy
import pandas as pd
import random
import numpy as np
from matplotlib import pyplot as plt
from rdkit import DataStructs
from molevogen.deepmolgen import smUtils
from molevogen.molevo.utils.loadModels import get_config_from_json, save_config_to_json
from molevogen.molevo.optimization.problem import chemicalProblem, chemicalReporter
from molevogen.molevo.optimization.evaluation import (
    MolecularDocking, SweetnessPrediction, numberLargeRings, ToxicityPrediction, AggregatedSum,
    MolecularWeight, NaturalProductScore, thresholding, logP, drd2Activity, QED, simpleChain,
    similarityToInitial, constrained_PlogP_improvement, syntheticAccessibility, Stereoisomers,
    SweetnessPredictionEnsemble, SweetnessPredictionNewEnsemble, DockingTartarus
)


class evolveTartarus(caseStudy):
    def __init__(self, configs):
        super(evolveTartarus, self).__init__(configs)
        self.name = "evolveTartarus"
        self.resNames = "\tSMILES\tdocking\tQED_score\tSA\tcombined_MW_logP_fitness\n"

        # self.filteredResults = pd.DataFrame(columns=["Generation", "SMILES", "docking", "QED_score", "SA", "combined_MW_logP_fitness"])

    def objective(self, configInsi, multiObjective=None):
        """ probSweet + NP  + MolQuality( inrangeMW - largeRing + ChiralCount - logP ) + nonTox"""

        # Use multiObjective from config, default to False if not specified
        if multiObjective is None:
            multiObjective = configInsi.get('multiObjective', False)

        # Get obabel path from config or use auto-detection
        obabel_path = configInsi.get('obabel_path', "auto")
        f1 = DockingTartarus(obabel_path=obabel_path, receptor=configInsi.get(
            'receptor'), threads=configInsi.get('threads'))

        f2 = QED()
        f3 = syntheticAccessibility()

        f4_1 = MolecularWeight()
        f4_2 = logP(maximize=False, worst_fitness=30.0)

        f4 = AggregatedSum([f4_1, f4_2], [-1, 1], maximize=False)

        if not multiObjective:
            f5 = AggregatedSum(
                [f1, f2, f3, f4], [-1, 1, -1, -1], maximize=True)
            problem = chemicalProblem([f5], configs=configInsi)
        else:
            problem = chemicalProblem([f1, f2, f3, f4], configs=configInsi)
            # problem = chemicalProblem([f1, f4], configs=configInsi)

        objectiveFuncNames = "docking;QED_score;SA;combined_MW_logP_fitness"
        objectiveFunctions = [f1, f2, f3, f4]

        print("\nObjective: Docking + QED_score + SA + combined_MW_logP_fitness ",
              "Multi-objective" if multiObjective else "Single-objective")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        self.filteredResults = pd.DataFrame(
            columns=["SMILES", "docking", "QED_score", "SA", "MW_fitness", "logP_fitness"])
        parts = []  # List to store DataFrame parts
        for i in range(self.configs["repeats"]):
            part = pd.read_csv(
                self.results[i], sep=";", header=0, index_col=False)
            parts.append(part)
        # Use pd.concat to merge all parts into the final DataFrame
        self.filteredResults = pd.concat(parts, ignore_index=True)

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
                self.configs["resultsPath"] + "nearestNeighbourSimilarity.jpg")

    def saveResults(self):
        self.filteredResults.to_csv(
            self.configs["resultsPath"]+"allFiltered.csv", sep=";")
        save_config_to_json(
            self.configs, self.configs["resultsPath"]+"configs.json")
