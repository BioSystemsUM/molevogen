from .case_study import caseStudy
import pandas as pd
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation.dockingTDC import TDCDockingDRD3

from concurrent.futures import ThreadPoolExecutor


class DockingObjective:
    """Docking wrapper supporting parallel batch evaluation."""

    def __init__(self, threads=1, max_workers=30):
        # Docking engine (AutoDock Vina via TDC setup)
        self.engine = TDCDockingDRD3(threads=threads)

        # Lower docking score is better (minimization)
        self.maximize = False

        # Maximum number of parallel docking workers
        self.max_workers = max_workers

    def __call__(self, smiles, batched=False, **kwargs):
        if batched:
            # Run docking in parallel for a batch of SMILES
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                results = list(executor.map(self.engine.calculate_score, smiles))
            return results

        # Single molecule docking
        return self.engine.calculate_score(smiles)

    def method_str(self):
        return "DRD3_Docking_TDC_Parallel"


class drd3(caseStudy):
    """Case study for docking optimization on the DRD3 target."""

    def __init__(self, configs):
        super().__init__(configs)
        self.name = "drd3"

    def objective(self, configInsi, multiObjective=None):
        # Single objective: docking score (minimization)
        threads = configInsi.get("threads", 1)
        f1 = DockingObjective(threads=threads, max_workers=threads)

        objectiveFunctions = [f1]
        objectiveFuncNames = "docking_score"

        # Header used in results formatting
        self.resNames = "\tSMILES\tdocking_score\n"

        problem = chemicalProblem(objectiveFunctions, configs=configInsi)

        print("\nDRD3 Docking Optimization (single objective):")
        print("   1. Raw Vina Score (Minimization)")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        # Load all repeated run result files and merge them
        parts = []
        for i in range(self.configs["repeats"]):
            import os

            if os.path.exists(self.results[i]):
                part = pd.read_csv(self.results[i], sep=";", header=0, index_col=False)
                parts.append(part)

        if parts:
            self.filteredResults = pd.concat(parts, ignore_index=True)

    def computeMetrics(self):
        # Minimal placeholder: currently only reports number of collected molecules
        if hasattr(self, "filteredResults"):
            print(f"\nDRD3 results: {len(self.filteredResults)} molecules collected")
        else:
            print("\nNo results to compute metrics.")

    def saveResults(self):
        # Save merged results and configs to disk
        from molevogen.molevo.utils.loadModels import save_config_to_json
        import os

        if not os.path.exists(self.configs["resultsPath"]):
            os.makedirs(self.configs["resultsPath"])

        self.filteredResults.to_csv(self.configs["resultsPath"] + "allFiltered.csv", sep=";")
        save_config_to_json(self.configs, self.configs["resultsPath"] + "configs.json")