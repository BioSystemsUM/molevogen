"""Build the curated 2026 sweetness dataset from the merged FooDB/gold source.

Canonicalizes every SMILES without stereochemistry, drops the molecules whose
label is contradicted elsewhere in the source, and keeps one record per
molecule.

Running this script is what produces the dataset the rest of the sweetness
work reads. It writes three files into data/sweetners26/:

    sweet26_clean.csv      one record per molecule, 65255 rows, 11121 of them
                           sweet. Every AutoML configuration under
                           configs/deepmolgen/sweet26/ takes this as its
                           dataset_path.
    label_conflicts.csv    the records discarded for holding contradictory
                           labels for the same molecule.
    cleaning_summary.csv   the per-step record counts reported in the methods
                           section.

Its input, merged_foodb_gold_sweetnessv3.csv, is the merge of FooDB with the
gold-standard taste datasets. The data directory is not versioned, so that
file has to be downloaded into data/sweetners26/ before this script can run.
It is archived at https://doi.org/10.5281/zenodo.24564585
"""
import os

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), *[".."] * 5))
DATA = os.path.join(REPO_ROOT, "data", "sweetners26")
OUT = DATA
os.makedirs(OUT, exist_ok=True)

# Merged FooDB and gold-standard taste source, the input this script curates.
CSV = os.path.join(DATA, "merged_foodb_gold_sweetnessv3.csv")
COL_SMILES = "smiles"
COL_LABEL = "sweet"

summary = []


def record(step, d):
    """Store how many records, sweet and not sweet, d holds at this step."""
    sweet = int((d[COL_LABEL] == 1).sum())
    summary.append({"step": step, "records": len(d),
                    "sweet": sweet, "not_sweet": len(d) - sweet})


# --- 1. canonicalize without stereochemistry ---------------------------------

def canon_flat(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


df = pd.read_csv(CSV)
df[COL_LABEL] = df[COL_LABEL].astype(int)
record("original dataset", df)

df["smiles_original"] = df[COL_SMILES]
df[COL_SMILES] = df[COL_SMILES].apply(canon_flat)
record("removed: invalid SMILES", df[df[COL_SMILES].isna()])
df = df.dropna(subset=[COL_SMILES]).reset_index(drop=True)
record("after canonicalization", df)


# --- 2. label conflicts ------------------------------------------------------

n_labels = df.groupby(COL_SMILES)[COL_LABEL].transform("nunique")
conflicts = df[n_labels > 1]
record("removed: conflicting labels", conflicts)
conflicts.to_csv(f"{OUT}/label_conflicts.csv", index=False)
n_conflicting_molecules = conflicts[COL_SMILES].nunique()


# --- 3. one record per molecule, conflicting ones excluded -------------------

without_conflicts = df[n_labels == 1]
clean = (without_conflicts
         .drop_duplicates(COL_SMILES, keep="first")
         .reset_index(drop=True))
record("removed: duplicates",
       without_conflicts[without_conflicts.duplicated(COL_SMILES,
                                                      keep="first")])
record("clean dataset", clean)

clean.to_csv(f"{OUT}/sweet26_clean.csv", index=False)


# --- 4. summary for the methods section --------------------------------------

summary_df = pd.DataFrame(summary)
summary_df.to_csv(f"{OUT}/cleaning_summary.csv", index=False)

print(summary_df.to_string(index=False))
print(f"\ndistinct molecules with conflicting labels: {n_conflicting_molecules}")
print(f"-> {OUT}/sweet26_clean.csv")
print(f"-> {OUT}/cleaning_summary.csv")
print(f"-> {OUT}/label_conflicts.csv")
