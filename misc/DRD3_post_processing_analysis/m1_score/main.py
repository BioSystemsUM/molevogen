#!/usr/bin/env python3
from pathlib import Path
import sys
import time
import logging
import tempfile
import pandas as pd

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from visualisation.scripts.m1_score.run_api import run_from_csv
from visualisation.scripts.m1_score.get_results import save_results_to_csv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("m1_score")

RESULT_DIRS = {
    '100Mol_SMILES_20Pop_5Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/VAE_SMILES_HighDiv_20p_5g2026-04-24_18-39-34_drd3_mosesVAE',
    '100Mol_SELFIES_20Pop_5Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/VAE_SELFIES_HighDiv_20p_5g/2026-04-24_11-50-59_drd3_mosesVAE',
    '500Mol_SMILES_50Pop_10Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/VAE_SMILES_HighOpt_50p_10g/2026-04-17_21-36-10_drd3_mosesVAE',
    '500Mol_SELFIES_50Pop_10Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/VAE_SELFIES_HighOpt_50p_10g/2026-04-17_22-21-43_drd3_mosesVAE',
    '1000Mol_SMILES_100Pop_10Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/VAE_SMILES_HighDiv_100p_10g(1000mol)2026-04-20_23-10-00_drd3_mosesVAE',
    '1000Mol_SELFIES_100Pop_10Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/VAE_SELFIES_HighDiv_100p_10g(1000mol)2026-04-20_23-07-47_drd3_mosesVAE',
    '5000Mol_SMILES_50Pop_100Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/5000_SMILES_drd3_50Pop100Gen2026-05-06_11-31-23_drd3_mosesVAE',
    '5000Mol_SELFIES_50Pop_100Gen': '/home/catarinagomes/molevogen/src/molevogen/molevo/results/DRD3/5000_SELFIES_50Pop100Gen2026-05-06_11-30-55_drd3_mosesVAE'
}

TOP_N = 10
POLL_WAIT_SECONDS = 60


def get_top10_from_csv(csv_path):
    """
    Extracts the top-N molecules from a COMPLETE CSV file based on docking score.

    Expected columns (case-insensitive):
        - smiles
        - docking_score

    Returns a standardized DataFrame containing:
        - SMILES
        - docking_score
        - source_file
        - rank
    """
    df = pd.read_csv(csv_path, sep=';')

    cols = {c.lower(): c for c in df.columns}
    smi_col = cols.get("smiles")
    score_col = cols.get("docking_score")

    if smi_col is None or score_col is None:
        raise ValueError(f"{csv_path.name}: missing required columns 'smiles' or 'docking_score'")

    df_top10 = (
        df[[smi_col, score_col]]
        .dropna()
        .sort_values(by=score_col, ascending=True)
        .head(TOP_N)
        .copy()
    )

    df_top10.columns = ["SMILES", "docking_score"]
    df_top10["source_file"] = csv_path.name
    df_top10["rank"] = range(1, len(df_top10) + 1)

    return df_top10


def main():
    """
    Runs MoleculeOne batch scoring across multiple result folders.

    For each result directory:
        - Finds all COMPLETE CSV files
        - Extracts the top-N molecules per file
        - Submits them to MoleculeOne
        - Waits a fixed interval
        - Fetches results and merges them into a single output CSV
    """
    logger.info("MoleculeOne batch submission started")

    for group_name, folder in RESULT_DIRS.items():
        result_path = Path(folder)

        if not result_path.exists():
            logger.warning("[%s] Results folder not found: %s", group_name, result_path)
            continue

        complete_files = sorted(result_path.glob("*COMPLETE*.csv"))
        logger.info("[%s] Found %d COMPLETE CSV files", group_name, len(complete_files))

        if not complete_files:
            continue

        manifest = []

        for csv_path in complete_files:
            try:
                top10_df = get_top10_from_csv(csv_path)

                # Write temporary file for MoleculeOne submission
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".csv",
                    delete=False,
                    encoding="utf-8"
                ) as tmp:
                    temp_path = Path(tmp.name)
                    top10_df[["SMILES", "docking_score"]].to_csv(tmp.name, index=False, sep=';')

                search_id, _ = run_from_csv(str(temp_path), sep=';')
                manifest.append((csv_path.name, search_id))

                logger.info("[%s] Submitted %s -> search_id=%s", group_name, csv_path.name, search_id)

            except Exception as e:
                logger.exception("[%s] Submission failed for %s: %s", group_name, csv_path.name, e)

        if not manifest:
            logger.warning("[%s] No submissions were performed", group_name)
            continue

        logger.info("[%s] Waiting %d seconds before retrieving results...", group_name, POLL_WAIT_SECONDS)
        time.sleep(POLL_WAIT_SECONDS)

        all_results = []

        for source_name, search_id in manifest:
            try:
                out_name = f"tmp_{group_name}_{Path(source_name).stem}_m1.csv"
                out_path = save_results_to_csv(search_id, out_name, sep=';')

                df_res = pd.read_csv(out_path, sep=';')
                df_res["source_file"] = source_name
                df_res["group_name"] = group_name
                all_results.append(df_res)

                logger.info("[%s] Successfully retrieved results for %s", group_name, source_name)

            except Exception as e:
                logger.exception("[%s] Result retrieval failed for %s: %s", group_name, source_name, e)

        if not all_results:
            logger.warning("[%s] No results retrieved", group_name)
            continue

        final_df = pd.concat(all_results, ignore_index=True)
        final_out = result_path / f"{group_name}_m1_results.csv"
        final_df.to_csv(final_out, index=False, sep=';', encoding='utf-8-sig')

        logger.info("[%s] Final results saved to %s", group_name, final_out)

    logger.info("All runs completed successfully")


if __name__ == "__main__":
    main()