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
    SweetnessPredictionEnsemble, SweetnessPredictionNewEnsemble, DockingTartarus, TartarusFilter
)


class evolveTartarusFilter(caseStudy):
    def __init__(self, configs):
        super(evolveTartarusFilter, self).__init__(configs)
        self.name = "evolveTartarusFilter"
        self.resNames = "\tSMILES\tdocking\tfilter_score\tQED_SA_thresholds\n"

        # self.filteredResults = pd.DataFrame(columns=["Generation", "SMILES", "docking", "filter_score", "QED_SA_thresholds"])

    def objective(self, configInsi, multiObjective=None):
        """ Docking (primary) + Filter optimization + QED/SA thresholding (constraints) """

        # Use multiObjective from config, default to False if not specified
        if multiObjective is None:
            multiObjective = configInsi.get('multiObjective', False)

        # Primary objective: Docking (same as original)
        obabel_path = configInsi.get('obabel_path', "auto")
        threads = configInsi.get('threads')
        print(f"🧵 Docking Threads Configuration: {threads}")
        f1 = DockingTartarus(obabel_path=obabel_path, receptor=configInsi.get(
            'receptor'), threads=threads)

        # Secondary objective: Filter score (helps molecules pass Tartarus filters)
        f2 = TartarusFilter(maximize=True, worst_fitness=0.0)

        # Third objective: QED and SA thresholds to distinguish good vs bad molecules
        # Returns 1.0 if QED >= 0.3 (good), 0.0 otherwise (bad)
        f3_1 = QED(threshold=0.3)
        # Returns 1.0 if SA <= 4.5 (good), 0.0 otherwise (bad)
        f3_2 = syntheticAccessibility(threshold=4.5)

        # Combination: sum of binary scores (0-2 range)
        # 2.0 = both constraints satisfied, 1.0 = one satisfied, 0.0 = none satisfied
        f3 = AggregatedSum([f3_1, f3_2], [1, 1], maximize=True)

        if not multiObjective:
            # Single objective: combine all three
            # Minimize docking, maximize filter & QED+SA
            f_combined = AggregatedSum([f1, f2, f3], [-1, 1, 1], maximize=True)
            problem = chemicalProblem([f_combined], configs=configInsi)
        else:
            # Multi-objective: separate all three objectives
            problem = chemicalProblem([f1, f2, f3], configs=configInsi)

        objectiveFuncNames = "docking;filter_score;QED_SA_thresholds"
        objectiveFunctions = [f1, f2, f3]

        print("\nObjective: Docking (primary) + Filter Score + QED/SA Thresholds (QED>=0.3, SA<=4.5) ",
              "Multi-objective" if multiObjective else "Single-objective")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        self.filteredResults = pd.DataFrame(
            columns=["SMILES", "docking", "filter_score", "QED_SA_thresholds"])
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
