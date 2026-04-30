from .case_study import caseStudy
import pandas as pd
from molevogen.molevo.optimization.problem import chemicalProblem
from molevogen.molevo.optimization.evaluation.dockingTDC import TDCDockingDRD3

from concurrent.futures import ThreadPoolExecutor

class DockingObjective:
    """Wrapper para o docking que suporta avaliação PARALELA em batch."""
    def __init__(self):
        self.engine = TDCDockingDRD3()
        self.maximize = False
        # Definimos o número de trabalhadores (ajusta conforme o teu servidor, ex: 20 ou 40)
        self.max_workers = 30 

    def __call__(self, smiles, batched=False, **kwargs):
        if batched:
            # Em vez de um loop normal, usamos threads para lançar vários dockings ao mesmo tempo
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # O executor.map distribui a lista de smiles pela função calculate_score
                results = list(executor.map(self.engine.calculate_score, smiles))
            return results
        
        return self.engine.calculate_score(smiles)

    def method_str(self):
        return "DRD3_Docking_TDC_Parallel"


class drd3(caseStudy):
    """Case study para otimização de docking no alvo DRD3."""

    def __init__(self, configs):
        super().__init__(configs)
        self.name = "drd3"

    def objective(self, configInsi, multiObjective=None):
        # Single objective: Docking Score via Vina/TDC
        f1 = DockingObjective()

        objectiveFunctions = [f1]
        objectiveFuncNames = "docking_score"
        self.resNames = "\tSMILES\tdocking_score\n"

        problem = chemicalProblem(objectiveFunctions, configs=configInsi)

        print("\nDRD3 Docking Optimization (single objective):")
        print("   1. Raw Vina Score (Minimization)")

        return problem, objectiveFuncNames, objectiveFunctions

    def parseResults(self):
        parts = []
        for i in range(self.configs["repeats"]):
            import os
            if os.path.exists(self.results[i]):
                part = pd.read_csv(self.results[i], sep=";", header=0, index_col=False)
                parts.append(part)
        if parts:
            self.filteredResults = pd.concat(parts, ignore_index=True)

    def computeMetrics(self):
        if hasattr(self, 'filteredResults'):
            print(f"\nDRD3 results: {len(self.filteredResults)} molecules collected")
        else:
            print("\nNo results to compute metrics.")

    def saveResults(self):
        from molevogen.molevo.utils.loadModels import save_config_to_json
        import os
        
        if not os.path.exists(self.configs["resultsPath"]):
            os.makedirs(self.configs["resultsPath"])
            
        self.filteredResults.to_csv(
            self.configs["resultsPath"] + "allFiltered.csv", sep=";")
        save_config_to_json(
            self.configs, self.configs["resultsPath"] + "configs.json")