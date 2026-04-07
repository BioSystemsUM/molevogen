from .case_study import caseStudy
import pandas as pd
import random
import numpy as np
from matplotlib import pyplot as plt
from rdkit import DataStructs
from molevogen.deepmolgen import smUtils
from molevogen.molevo.utils.loadModels import get_config_from_json, save_config_to_json
from molevogen.molevo.optimization.problem import chemicalProblem, chemicalReporter
from molevogen.molevo.optimization.evaluation import MTBInhibitionPrediction, TartarusFilter, AggregatedSum, QED, syntheticAccessibility, ToxicityPrediction, lipinski_rules, QED_SA_Thresholds, NoveltyFilter


class evolveMTB(caseStudy):
    def __init__(self, configs):
        super(evolveMTB, self).__init__(configs)
        self.name = "evolveMTB"
        self.resNames = "\tSMILES\tmtb_h37rv_resistant_avg\ttoxicity_score\tlipinski_score\tQED_SA_score\tnovelty_score\n"

    def objective(self, configInsi, multiObjective=None):
        """ 5-objective MTB optimization: H37Rv + Toxicity + Lipinski + QED/SA + Novelty """

        # Use multiObjective from config, default to True for 5-objective optimization
        if multiObjective is None:
            multiObjective = configInsi.get('multiObjective', True)

        # Get MTB prediction settings
        mtb_deployment_dir = configInsi.get('mtb_deployment_dir', None)

        print(f"🦠 4-Objective MTB Optimization Configuration:")
        print(f"   MTB deployment dir: {mtb_deployment_dir or 'auto-detect'}")

        # Objective 1: Combined H37Rv + Resistant probabilities (0-1, 1=ideal)
        # Use new task 'average_h37rv_resistant' to efficiently exclude MDR
        f1 = MTBInhibitionPrediction(
            task='average_h37rv_resistant', deployment_dir=mtb_deployment_dir, maximize=True, worst_fitness=0.0)

        # Objective 2: Toxicity score (0-1, 1=non-toxic/ideal)
        # ToxicityPrediction already returns 0-1 where 1.0 = non-toxic (ideal)
        f2 = ToxicityPrediction(configInsi)

        # Objective 3: Enhanced Lipinski's filter - FRACTIONAL MODE
        # Fractional scoring: score = rules_passed / 5 (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        # Enhanced rules: MW[250-500], LogP[-0.4,5], HBD≤5, HBA≤10, TPSA<140
        f3 = lipinski_rules(maximize=True, worst_fitness=0.0, strict_mode=False,
                            mw_max=500, mw_min=250, logp_max=5.0, logp_min=-0.4, tpsa_max=140)

        # Objective 4: QED + SA combined continuous score
        # Continuous: (QED + normalized_SA) / 2, provides smooth gradient for optimization
        f4 = QED_SA_Thresholds(
            continuous=True, maximize=True, worst_fitness=0.0)

        # Objective 5: Novelty filter - CONTINUOUS MODE
        # Continuous: returns 1 - max_similarity (smooth gradient instead of binary pass/fail)
        training_data_path = "data/mtb_all_actives_no_stereo.smi"
        f5 = NoveltyFilter(training_data_path=training_data_path, similarity_threshold=0.7,
                           continuous=True, maximize=True, worst_fitness=0.0)

        if not multiObjective:
            # Single objective: combine all five with equal weights
            f_combined = AggregatedSum([f1, f2, f3, f4, f5], [
                                       1, 1, 1, 1, 1], maximize=True)
            problem = chemicalProblem([f_combined], configs=configInsi)
        else:
            # Multi-objective: separate all five objectives
            problem = chemicalProblem([f1, f2, f3, f4, f5], configs=configInsi)

        objectiveFuncNames = "mtb_antimicrobial_activity;toxicity_score;lipinski_score;QED_SA_score;novelty_score"
        objectiveFunctions = [f1, f2, f3, f4, f5]

        print(f"\n🎯 5-Objective Optimization (Continuous Scoring):")
        print(f"   1. MTB Antimicrobial Activity (H37Rv+Resistant average, 0-1, 1=ideal)")
        print(f"   2. Toxicity Score (0-1, 1=non-toxic)")
        print(
            f"   3. Enhanced Lipinski (FRACTIONAL: score = rules_passed/5, MW[250-500], LogP[-0.4,5], HBD≤5, HBA≤10, TPSA<140)")
        print(f"   4. QED+SA Score (continuous: (QED + norm_SA) / 2)")
        print(f"   5. Novelty Score (continuous: 1 - max_similarity vs training set)")
        print(
            f"   Mode: {'Multi-objective' if multiObjective else 'Single-objective'}")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        self.filteredResults = pd.DataFrame(
            columns=["SMILES", "mtb_h37rv_resistant_avg", "toxicity_score", "lipinski_score", "QED_SA_score", "novelty_score"])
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
