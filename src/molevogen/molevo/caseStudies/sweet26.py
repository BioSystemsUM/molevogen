"""
Sweetener design case study, scored by a DeepMol model trained in
predictiveModels/sweetEnsemble/new_analysis/.

The objective composition follows evolve_sweet.py, minus natural-product
likeness: sweetness + a molecular-quality aggregate carrying toxicity. The
other change is where sweetness comes from. evolve_sweet.py reads it from the
DeepSweet ensemble over HTTP, which needs its own Python 3.7 container running
first. Here it comes from a single trained model in the `deepmol` env, driven
over a pipe, so a run needs nothing started by hand.

evolve_sweet.py is left as it is, so the two can be compared.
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
    AggregatedSum,
    MolecularWeight,
    Stereoisomers,
    ToxicityPrediction,
    logP,
    numberLargeRings,
)
from molevogen.molevo.optimization.evaluation.sweetnessDeepMol import SweetnessDeepMol

from molevogen.molevo.utils.loadModels import save_config_to_json


class sweet(caseStudy):
    """probSweet + MolQuality(inrangeMW - largeRing + chiral - logP + nonTox)"""

    def __init__(self, configs):
        super(sweet, self).__init__(configs)
        self.name = "sweet"

        # Two names because two values are written per molecule, in both
        # modes: the EA stores one score per objective ([probSweet,
        # MolQuality] multi-objective), and in single-objective mode
        # AggregatedSum reports those same two as its components.
        #
        # evolve_sweet.py declares six here instead, naming the quality
        # aggregate's parts. savePop then writes three values under six
        # headers: largeRing/logP/nonTox come out empty and the aggregate
        # lands under "MW", so that column reads 1.7-4.1 and looks like a
        # molecular weight while being nothing of the sort.
        self.resNames = "\tSMILES\tprobSweet\tMolQuality\n"

        # Built on first use and kept across repeats. repeatOptimization calls
        # objective() once per repeat, and a fresh SweetnessDeepMol each time
        # would start a new worker and pay the ~12 s model load again.
        self._sweetness = None

    def objective(self, configInsi, multiObjective=True):
        if self._sweetness is None:
            self._sweetness = SweetnessDeepMol(configInsi)
        f1 = self._sweetness

        # Molecular quality, aggregated with the weights from evolve_sweet.py:
        # MW in range and chirality rewarded, large rings and logP penalised,
        # non-toxicity weighted double.
        f3_1 = MolecularWeight()
        f3_2 = numberLargeRings()
        f3_3 = Stereoisomers()
        f3_4 = logP(maximize=False, worst_fitness=30.0)
        f3_5 = ToxicityPrediction(configInsi)

        f3 = AggregatedSum(
            [f3_1, f3_2, f3_3, f3_4, f3_5],
            [1, -1 / 14, 1, -1 / 25, 2],
        )

        if not multiObjective:
            f_all = AggregatedSum([f1, f3], [1, 1])
            problem = chemicalProblem([f_all], configs=configInsi)
        else:
            problem = chemicalProblem([f1, f3], configs=configInsi)

        objectiveFuncNames = "probSweet;MolQuality"

        # The top-level objectives, not the quality aggregate's parts. savePop
        # walks these in step with the stored objectives to undo jMetal's
        # negation of maximization objectives (ea_utils.py), so index j must be
        # the function that produced objective j. Listing f3_1 at index 1 puts
        # MolecularWeight where the aggregate belongs; both happen to be
        # maximize=True today, so the sign comes out right by coincidence
        # rather than by construction.
        objectiveFunctions = [f1, f3]

        print(
            "\nObjective: sweetness (DeepMol) + MolQuality + nonTox",
            "Multi-objective" if multiObjective else "Single-objective",
        )
        print(f"   sweetness model: {f1.engine.method_str()}")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        results_list = []
        for i in range(self.configs["repeats"]):
            part = pd.read_csv(self.results[i], sep=";", header=0, index_col=False)
            results_list.append(part)

        self.filteredResults = pd.concat(results_list, ignore_index=True)

    def computeMetrics(self):
        # Nearest-neighbour similarity histogram: how much of the output is
        # genuinely distinct rather than the same scaffold rediscovered.
        listSMILES = self.filteredResults["SMILES"].to_list()
        if len(listSMILES) > 1024:
            listSMILES = random.sample(listSMILES, 1024)
        all_fingerprints = smUtils.SMILEStoFingerprints(listSMILES)

        all_sims = np.zeros((len(all_fingerprints), len(all_fingerprints)))
        for i, fps_1 in enumerate(all_fingerprints[:-1]):
            all_sims[i, i + 1:] = DataStructs.BulkTanimotoSimilarity(
                fps_1, all_fingerprints[i + 1:]
            )
            all_sims[:, i] = all_sims[i, :]

        if len(all_sims) > 0:
            binss = [x / 1000 for x in range(25, 1000, 50)]
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(20, 10))
            fig.subplots_adjust(
                top=0.995, bottom=0.07, left=0.045, right=0.99, hspace=0.0, wspace=0.0
            )
            ax.hist(np.max(all_sims, axis=0), rwidth=0.7, bins=binss)
            ax.set_xticks(binss)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(15)

            plt.savefig(
                self.configs["basePath"]
                + self.configs["resultsPath"]
                + "nearestNeighbourSimilarity.jpg"
            )
            plt.close(fig)

    def saveResults(self):
        self.filteredResults.to_csv(
            self.configs["resultsPath"] + "allFiltered.csv", sep=";"
        )
        save_config_to_json(
            self.configs, self.configs["resultsPath"] + "configs.json"
        )

        # Releases the worker once the run is done rather than waiting for
        # interpreter shutdown, so it is not holding its model while results
        # are being written up.
        if self._sweetness is not None:
            self._sweetness.close()
