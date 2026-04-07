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
    SweetnessPredictionEnsemble, SweetnessPredictionNewEnsemble, DockingTartarus, DockingTartarusScore
)


class evolveTartarusDocking(caseStudy):
    def __init__(self, configs):
        super(evolveTartarusDocking, self).__init__(configs)
        self.name = "evolveTartarusDocking"
        self.resNames = "\tSMILES\tdocking\n"

    def objective(self, configInsi, multiObjective=False):
        """
        Single-objective optimization of docking score using DockingTartarusPerform (perform_calc_single logic).
        """
        f1 = DockingTartarusScore(
            obabel_path="/home/malves/miniconda3/envs/tartarus/bin/obabel",
            receptor=configInsi.get('receptor', '4lde'),
            docking_program='qvina',
            threads=configInsi.get('threads', 40)
        )
        multiObjective = False  # Force single-objective for this case
        problem = chemicalProblem([f1], configs=configInsi)
        objectiveFuncNames = "docking"
        objectiveFunctions = [f1]

        print("\nObjective: Docking 4LDE Only (perform_calc_single logic) ",
              "Multi-objective" if multiObjective else "Single-objective")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        self.filteredResults = pd.DataFrame(columns=["SMILES", "docking"])
        parts = []
        for i in range(self.configs["repeats"]):
            part = pd.read_csv(
                self.results[i], sep=";", header=0, index_col=False)
            parts.append(part)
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
            binss = [x / 1000 for x in range(25, 1000, 50)]
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(20, 10))
            fig.subplots_adjust(top=0.995, bottom=0.07,
                                left=0.045, right=0.99, hspace=0.0, wspace=0.0)
            ax.hist(np.max(all_sims, axis=0), rwidth=0.7, bins=binss)
            ax.set_xticks(binss)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontsize(15)

            plt.savefig(self.configs["resultsPath"] +
                        "nearestNeighbourSimilarity.jpg")

    def saveResults(self):
        self.filteredResults.to_csv(
            self.configs["resultsPath"] + "allFiltered.csv", sep=";")
        save_config_to_json(
            self.configs, self.configs["resultsPath"] + "configs.json")
