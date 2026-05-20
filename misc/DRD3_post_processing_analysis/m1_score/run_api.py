import os
import pandas as pd
from requests import HTTPError
from m1wrapper import MoleculeOneWrapper, DetailLevel, InvalidTargetStrategy, Priority

api_token = 'd3ea682871b04803b423846335e05cc3_c25f16e3f74944d88de4f7cdef1bc265'
API_URL = 'https://retro.app.molecule.one'

m1wrapper = MoleculeOneWrapper(api_token, API_URL)

output_dir = 'm1_scores_results'
top_n = 10
score_column = 'docking_score'
smiles_column = 'SMILES'

os.makedirs(output_dir, exist_ok=True)


def get_wrapper():
    """Returns the global MoleculeOne API wrapper instance."""
    return m1wrapper


def pick_targets(df, top_n=top_n, score_col=score_column, smiles_col=smiles_column):
    """
    Selects the top N molecules to submit to MoleculeOne.

    If a docking score column exists, molecules are ranked by best (lowest) score.
    Otherwise, the first N rows are selected.
    """
    if smiles_col not in df.columns:
        raise ValueError(f"Required column '{smiles_col}' not found in the input DataFrame.")

    if score_col in df.columns:
        ordered = df.sort_values(by=score_col, ascending=True)
    else:
        ordered = df.copy()

    return ordered.head(top_n).copy()


def submit_batch_search(targets, search_name):
    """
    Submits a batch search request to MoleculeOne.

    SMILES strings are first validated individually to filter out molecules
    rejected by the API ("Smiles cannot be processed"). Only valid targets
    are included in the final batch submission.
    """
    wrapper = get_wrapper()

    valid_targets = []
    skipped = []

    # Step 1: validate targets individually and skip invalid SMILES
    for i, s in enumerate(targets):
        try:
            _ = wrapper.run_batch_search(
                targets=[s],
                detail_level=DetailLevel.BEST_PATH,
                invalid_target_strategy=InvalidTargetStrategy.REJECT,
                name=f"{search_name}_probe_{i}",
                parameters={
                    'availability_tier': 3,
                    'length': 'short',
                    'model': 'metro',
                    'synthesis_scale': 'millimolar',
                    'reaction_confidence_threshold': 'high',
                    'min_reference_count': 10,
                    'excluded_smiles': [],
                    'min_n_providers': 3,
                    'max_n_atoms': 1000,
                    'max_price': 100000,
                    'max_price_per_gram': 100000,
                },
                priority=Priority.LOW,
            )
            valid_targets.append(s)

        except HTTPError as e:
            if "Smiles cannot be processed" in str(e):
                print(f"[WARNING] Skipping invalid SMILES (M1 rejected): {s}")
                skipped.append(s)
            else:
                raise

    if not valid_targets:
        raise RuntimeError("No valid SMILES were found for submission.")

    # Step 2: submit the final batch using only valid targets
    search = wrapper.run_batch_search(
        targets=valid_targets,
        detail_level=DetailLevel.BEST_PATH,
        invalid_target_strategy=InvalidTargetStrategy.REJECT,
        name=search_name,
        parameters={
            'availability_tier': 3,
            'length': 'short',
            'model': 'metro',
            'synthesis_scale': 'millimolar',
            'reaction_confidence_threshold': 'high',
            'min_reference_count': 10,
            'excluded_smiles': [],
            'min_n_providers': 3,
            'max_n_atoms': 1000,
            'max_price': 100000,
            'max_price_per_gram': 100000,
        },
        priority=Priority.LOW,
    )

    return search.search_id, valid_targets, skipped


def run_from_csv(csv_path, sep=';'):
    """
    Loads a CSV file, selects the top molecules, submits them to MoleculeOne,
    and saves submission metadata locally.
    """
    df = pd.read_csv(csv_path, sep=sep)
    top_df = pick_targets(df)

    targets_raw = top_df[smiles_column].dropna().astype(str).tolist()
    search_name = os.path.splitext(os.path.basename(csv_path))[0]

    search_id, valid_targets, skipped = submit_batch_search(targets_raw, search_name)

    out = pd.DataFrame({
        'SMILES': valid_targets,
        'rank': range(1, len(valid_targets) + 1),
        'search_id': search_id,
        'source_csv': os.path.basename(csv_path),
        'search_name': search_name,
    })

    out_path = os.path.join(output_dir, f'{search_name}_m1_targets.csv')
    out.to_csv(out_path, index=False)

    # Optional: log skipped SMILES for traceability
    if skipped:
        skipped_path = os.path.join(output_dir, f'{search_name}_skipped_smiles.txt')
        with open(skipped_path, 'w') as f:
            for s in skipped:
                f.write(s + '\n')

    with open(os.path.join(output_dir, f'{search_name}_search_id.txt'), 'w') as f:
        f.write(search_id)

    return search_id, out_path