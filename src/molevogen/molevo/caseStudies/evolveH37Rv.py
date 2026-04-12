from .case_study import caseStudy
import os
import pandas as pd
import random
import numpy as np
from matplotlib import pyplot as plt
from rdkit import DataStructs
from molevogen.deepmolgen import smUtils
from molevogen.molevo.utils.loadModels import save_config_to_json
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation import (
    AggregatedSum, ToxicityPrediction, lipinski_rules,
    QED_SA_Thresholds, NoveltyFilter,
)
from molevogen.molevo.optimization.evaluation.h37rv_regression import H37RvRegressionPrediction


class evolveH37Rv(caseStudy):
    def __init__(self, configs):
        super().__init__(configs)
        self.name = "evolveH37Rv"

    def objective(self, configInsi, multiObjective=None):
        """H37Rv optimization using regression model.

        Supports two layouts controlled by 'num_objectives' config key:
          - 4: H37Rv | Toxicity | DrugLikeness(Lipinski+QED/SA) | Novelty  (recommended)
          - 5: H37Rv | Toxicity | Lipinski | QED/SA | Novelty
        """

        if multiObjective is None:
            multiObjective = configInsi.get('multiObjective', True)

        num_objectives = configInsi.get('num_objectives', 4)

        h37rv_deployment_dir = configInsi.get('h37rv_deployment_dir', None)
        score_mode = configInsi.get('h37rv_score_mode', 'sigmoid')
        sigmoid_steepness = configInsi.get('h37rv_sigmoid_steepness', 2.0)
        mic_log_threshold = configInsi.get('h37rv_mic_log_threshold', -1.0)
        h37rv_gpu = configInsi.get('h37rv_gpu', configInsi.get('gpu', 0))
        h37rv_device = configInsi.get('h37rv_device', 'cuda')

        print("H37Rv Regression Optimization Configuration:")
        print(f"   Deployment dir: {h37rv_deployment_dir or 'auto-detect'}")
        print(f"   Score mode: {score_mode} (steepness={sigmoid_steepness}, threshold={mic_log_threshold})")
        print(f"   GPU: {h37rv_gpu}, Device: {h37rv_device}")
        print(f"   Objectives: {num_objectives}")

        # Objective 1: H37Rv regression (primary objective)
        f1 = H37RvRegressionPrediction(
            deployment_dir=h37rv_deployment_dir,
            score_mode=score_mode,
            sigmoid_steepness=sigmoid_steepness,
            mic_log_threshold=mic_log_threshold,
            gpu=h37rv_gpu, device=h37rv_device,
            maximize=True, worst_fitness=0.0)

        # Objective 2: Toxicity safety (0-1, 1=non-toxic)
        f2 = ToxicityPrediction(configInsi)

        # Drug-likeness components
        f_lipinski = lipinski_rules(maximize=True, worst_fitness=0.0, strict_mode=False,
                                    mw_max=500, mw_min=250, logp_max=5.0, logp_min=-0.4, tpsa_max=140)
        f_qed_sa = QED_SA_Thresholds(continuous=True, maximize=True, worst_fitness=0.0)

        # Novelty filter
        training_data_rel = configInsi.get(
            'novelty_training_data', 'data/mtb_all_actives_no_stereo.smi')
        # Resolve relative paths against basePath
        if not os.path.isabs(training_data_rel):
            training_data_path = os.path.join(configInsi['basePath'], training_data_rel)
        else:
            training_data_path = training_data_rel
        similarity_threshold = configInsi.get('novelty_threshold', 0.7)
        f_novelty = NoveltyFilter(training_data_path=training_data_path,
                                  similarity_threshold=similarity_threshold,
                                  continuous=True, maximize=True, worst_fitness=0.0)

        if num_objectives == 4:
            # 4-objective: combine Lipinski + QED/SA into single drug-likeness score
            f3 = AggregatedSum([f_lipinski, f_qed_sa], [0.5, 0.5], maximize=True)
            f4 = f_novelty
            objectiveFunctions = [f1, f2, f3, f4]
            objectiveFuncNames = "h37rv_regression;toxicity_score;drug_likeness;novelty_score"
            self.resNames = "\tSMILES\th37rv_regression\ttoxicity_score\tdrug_likeness\tnovelty_score\n"

            if not multiObjective:
                # Weighted: H37Rv > Toxicity > DrugLikeness > Novelty
                weights = configInsi.get('so_weights', [3, 2, 1, 1])
                f_combined = AggregatedSum(objectiveFunctions, weights, maximize=True)
                problem = chemicalProblem([f_combined], configs=configInsi)
            else:
                problem = chemicalProblem(objectiveFunctions, configs=configInsi)

            print("\n4-Objective Optimization (recommended for NSGA-III):")
            print(f"   1. H37Rv Regression ({score_mode}, steepness={sigmoid_steepness}, threshold={mic_log_threshold})")
            print("   2. Toxicity Safety (0-1)")
            print("   3. Drug-likeness (Lipinski + QED/SA combined)")
            print(f"   4. Novelty (1 - max_similarity, threshold={similarity_threshold})")

        else:
            # 5-objective: separate all objectives
            f3 = f_lipinski
            f4 = f_qed_sa
            f5 = f_novelty
            objectiveFunctions = [f1, f2, f3, f4, f5]
            objectiveFuncNames = "h37rv_regression;toxicity_score;lipinski_score;QED_SA_score;novelty_score"
            self.resNames = "\tSMILES\th37rv_regression\ttoxicity_score\tlipinski_score\tQED_SA_score\tnovelty_score\n"

            if not multiObjective:
                weights = configInsi.get('so_weights', [3, 2, 1, 1, 1])
                f_combined = AggregatedSum(objectiveFunctions, weights, maximize=True)
                problem = chemicalProblem([f_combined], configs=configInsi)
            else:
                problem = chemicalProblem(objectiveFunctions, configs=configInsi)

            print("\n5-Objective Optimization:")
            print(f"   1. H37Rv Regression ({score_mode}, steepness={sigmoid_steepness}, threshold={mic_log_threshold})")
            print("   2. Toxicity Safety (0-1)")
            print("   3. Lipinski (fractional)")
            print("   4. QED+SA (continuous)")
            print(f"   5. Novelty (threshold={similarity_threshold})")

        print(f"   Mode: {'Multi-objective' if multiObjective else 'Single-objective'}")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        parts = []
        for i in range(self.configs["repeats"]):
            part = pd.read_csv(self.results[i], sep=";", header=0, index_col=False)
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
            binss = [x/1000 for x in range(25, 1000, 50)]
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(20, 10))
            fig.subplots_adjust(top=0.995, bottom=0.07,
                                left=0.045, right=0.99, hspace=0.0, wspace=0.0)
            ax.hist(np.max(all_sims, axis=0), rwidth=0.7, bins=binss)
            ax.set_xticks(binss)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontsize(15)
            plt.savefig(self.configs["resultsPath"] + "nearestNeighbourSimilarity.jpg")

    def saveResults(self):
        self.filteredResults.to_csv(
            self.configs["resultsPath"] + "allFiltered.csv", sep=";")
        save_config_to_json(
            self.configs, self.configs["resultsPath"] + "configs.json")
