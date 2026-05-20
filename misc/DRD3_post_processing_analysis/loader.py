import os
import glob
import json
import pandas as pd

class MolevoRun:
    def __init__(self, name, path):
        self.name = name
        self.path = path
        self.config = self._load_config()
        
        # File path lists for the different run outputs
        self.csv_complete = sorted(glob.glob(os.path.join(path, "*_COMPLETE_*.csv")))
        self.csv_final = sorted(glob.glob(os.path.join(path, "*_FINAL_*.csv")))
        self.pkl_evolution = sorted(glob.glob(os.path.join(path, "*_evolution_data.pkl")))
        self.m1_scores_csv = sorted(glob.glob(os.path.join(path, "*m1_results.csv")))
        
        # Additional useful outputs
        self.diverse_top_csv = os.path.join(path, "diverse_top_molecules.csv")
        self.all_filtered_csv = os.path.join(path, "allFiltered.csv")

    def _load_config(self):
        """
        Loads the run configuration file (configs.json) if available.
        Returns an empty dictionary if the file is missing.
        """
        config_path = os.path.join(self.path, 'configs.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        return {}

    def get_summary(self):
        """
        Returns a compact summary of the run configuration, including
        key algorithm parameters and operator settings.
        """
        operators = self.config.get('operators', {})
        mutation_cfg = operators.get('mutation', {})
        mutation_ops = mutation_cfg.get('operators', [])
        
        # Extract GaussianMutation rate if present
        gaussian_rate = "N/A"
        for op in mutation_ops:
            if op.get('type') == 'GaussianMutation':
                gaussian_rate = op.get('rate')
                break

        return {
            "Name": self.name,
            "Algorithm": self.config.get('algorithm'),
            "Format": "SELFIES" if "SELFIES" in str(self.config.get('deepmolgen_results_dir', '')) else "SMILES",
            "Repeats": len(self.csv_complete),
            "Generations": self.config.get('generations'),
            "Pop Size": self.config.get('init_pop_size'),
            "Mut Prob": mutation_cfg.get('probability'),
            "Gauss Rate": gaussian_rate,
            "Cross Prob": operators.get('crossover', {}).get('probability')
        }

    def load_complete_csv(self, run_index=0):
        """
        Loads a COMPLETE CSV file for a specific repeat index.
        Uses sep=';' to match the expected file formatting.
        """
        if run_index < len(self.csv_complete):
            return pd.read_csv(self.csv_complete[run_index], sep=';')

        print(f"[ERROR] Repeat index {run_index} not found for run '{self.name}'.")
        return None

    def __repr__(self):
        return f"<MolevoRun: {self.name} ({len(self.csv_complete)} repeats)>"