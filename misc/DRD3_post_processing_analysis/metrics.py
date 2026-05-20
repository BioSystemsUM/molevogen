import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit import RDLogger

# Disable unnecessary RDKit logs
RDLogger.DisableLog('rdApp.*')

from tdc.chem_utils.oracle.filter import MolFilter

class MoleculeMetrics:
    """
    Computes evaluation metrics for a set of generated molecules.
    """
    def __init__(self, training_smiles_list):
        # Convert training list into a SET of canonical SMILES for O(1) lookup.
        # This avoids novelty computation taking hours.
        print("Preparing training set for novelty...")
        self.training_smiles_set = self._canonicalize_list(training_smiles_list)
        
        # Initialize TDC filter (structural alerts only)
        self.mol_filter = MolFilter(filters=["PAINS", "SureChEMBL", "Glaxo"], property_filters_flag=False)
        self.fp_gen = GetMorganGenerator(radius=2, fpSize=2048)

    def _canonicalize_list(self, smiles_list):
        """Helper to ensure we compare SMILES in the same canonical form."""
        can_set = set()
        for s in smiles_list:
            mol = Chem.MolFromSmiles(str(s))
            if mol:
                can_set.add(Chem.MolToSmiles(mol))
        return can_set

    def calculate_all(self, df, m1_mean=None):
        df = df.copy()
        cols = {c.lower(): c for c in df.columns}
        smi_col = cols.get('smiles')
        score_col = cols.get('docking_score')

        if smi_col is None or score_col is None:
            raise ValueError("Columns 'smiles' and 'docking_score' are required.")

        # 1. Validation and canonicalization
        df['mol'] = df[smi_col].apply(lambda x: Chem.MolFromSmiles(str(x)) if pd.notna(x) else None)
        df_valid = df.dropna(subset=['mol']).copy()

        if df_valid.empty:
            res = {k: np.nan for k in ['top100', 'top10', 'top1', 'diversity', 'novelty', '%pass', 'top1-p']}
            res['m1_mean'] = m1_mean
            return res

        df_valid['canonical_smiles'] = df_valid['mol'].apply(Chem.MolToSmiles)
        
        # Sort by docking score (lower is better)
        df_valid = df_valid.sort_values(by=score_col, ascending=True).reset_index(drop=True)

        res = {}

        # 2. Docking scores (Top 100, 10, 1)
        res['top100'] = df_valid[score_col].head(100).mean()
        res['top10'] = df_valid[score_col].head(10).mean()
        res['top1'] = df_valid[score_col].iloc[0]

        # 3. Diversity (Top 100) using mean Tanimoto distance
        res['diversity'] = self._compute_diversity(df_valid.head(100))

        # 4. Novelty (generated unique vs training)
        gen_smiles_unique = set(df_valid['canonical_smiles'].unique())
        if self.training_smiles_set:
            # Fraction of molecules NOT present in training set
            novel_count = sum(1 for s in gen_smiles_unique if s not in self.training_smiles_set)
            res['novelty'] = novel_count / len(gen_smiles_unique)
        else:
            res['novelty'] = np.nan

        # 5. % Pass (TDC MolFilter on full set)
        all_smiles = df_valid['canonical_smiles'].tolist()
        passed_smiles_list = self.mol_filter(all_smiles)
        passed_set = set(passed_smiles_list)
        
        df_valid['passes_filter'] = df_valid['canonical_smiles'].apply(lambda x: x in passed_set)
        res['%pass'] = float(df_valid['passes_filter'].mean())

        # 6. Top1-p (best docking score among those that passed the filter)
        passed_df = df_valid[df_valid['passes_filter']]
        res['top1-p'] = passed_df[score_col].min() if not passed_df.empty else np.nan
        
        res['m1_mean'] = m1_mean
        return res

    def _compute_diversity(self, df_top100):
        """Computes internal diversity using BulkTanimoto for speed."""
        fps = []
        for s in df_top100['canonical_smiles']:
            mol = Chem.MolFromSmiles(s)
            if mol:
                fps.append(self.fp_gen.GetFingerprint(mol))
        
        if len(fps) < 2:
            return np.nan

        distances = []
        for i in range(len(fps)):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:])
            distances.extend([1 - x for x in sims])

        return float(np.mean(distances)) if distances else np.nan