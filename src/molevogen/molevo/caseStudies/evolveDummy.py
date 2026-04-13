from .case_study import caseStudy
import pandas as pd
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation import QED


class evolveDummy(caseStudy):
    """Simple single-objective case study using lightweight RDKit descriptors.

    Optimises a weighted sum of logP and QED — no external models, no GPU
    required.  Intended as a quick smoke-test / template for new case studies.
    """

    def __init__(self, configs):
        super().__init__(configs)
        self.name = "evolveDummy"

    def objective(self, configInsi, multiObjective=None):
        # Single objective: QED (continuous 0-1, no external models needed)
        f1 = QED()

        objectiveFunctions = [f1]
        objectiveFuncNames = "QED"
        self.resNames = "\tSMILES\tQED\n"

        problem = chemicalProblem(objectiveFunctions, configs=configInsi)

        print("\nDummy Optimization (single objective):")
        print("   1. QED (continuous 0-1)")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        parts = []
        for i in range(self.configs["repeats"]):
            part = pd.read_csv(self.results[i], sep=";", header=0, index_col=False)
            parts.append(part)
        self.filteredResults = pd.concat(parts, ignore_index=True)

    def computeMetrics(self):
        print(f"\nDummy results: {len(self.filteredResults)} molecules collected")

    def saveResults(self):
        from molevogen.molevo.utils.loadModels import save_config_to_json
        self.filteredResults.to_csv(
            self.configs["resultsPath"] + "allFiltered.csv", sep=";")
        save_config_to_json(
            self.configs, self.configs["resultsPath"] + "configs.json")
