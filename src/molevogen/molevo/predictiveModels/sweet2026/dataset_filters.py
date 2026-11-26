"""
Whole-dataset preprocessing steps applied before featurization/split:
undersampling the majority class and excluding an NPClassifier pathway
(e.g. terpenoids), both driven by config so a run stays reproducible from
its YAML alone.

Both operate on a deepmol SmilesDataset and return a new one built with
select_to_split(), the same pattern already used elsewhere in the pipeline
(automl_pipeline.py's per-featurizer survivor-mask selection).
"""

import os

import numpy as np
import pandas as pd


def undersample_majority(dataset, majority_label, max_count, seed=42):
    """
    Randomly cap the rows whose label equals `majority_label` to `max_count`.
    Every other row (the minority class) is kept untouched. No-op if the
    majority class is already at or below max_count.
    """
    labels = np.asarray(dataset.y).astype(float).ravel()
    majority_mask = labels == float(majority_label)
    majority_indices = np.where(majority_mask)[0]
    minority_indices = np.where(~majority_mask)[0]

    if len(majority_indices) > max_count:
        rng = np.random.RandomState(seed)
        majority_indices = rng.choice(
            majority_indices, size=max_count, replace=False
        )

    print(
        f"Undersampling label={majority_label}: "
        f"{int(majority_mask.sum())} -> {len(majority_indices)} "
        f"(kept {len(minority_indices)} minority rows untouched)"
    )

    keep_indices = np.sort(
        np.concatenate([majority_indices, minority_indices])
    )
    return dataset.select_to_split(keep_indices)


def classify_np_pathways(dataset, dataset_path, cache_dir="checkpoints/cache"):
    """
    Classify every molecule's NPClassifier pathway (e.g. "Terpenoids",
    "Alkaloids", "Polyketides", ...), caching the result to
    {cache_dir}/{dataset_basename}_np_pathway.csv keyed by id, so repeated
    runs against the same dataset skip the classifier entirely. New ids
    (e.g. after a config change upstream) are classified and appended to
    the cache instead of forcing a full recompute.

    Returns an array of pathway strings (or None), aligned to dataset.ids.
    """
    from torch_np_classifier import NPClassifierPipeline

    os.makedirs(cache_dir, exist_ok=True)
    dataset_basename = os.path.splitext(os.path.basename(dataset_path))[0]
    cache_path = f"{cache_dir}/{dataset_basename}_np_pathway.csv"

    pathway_by_id = {}
    if os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, dtype={"ids": str})
        pathway_by_id = dict(zip(cached["ids"], cached["np_pathway"]))

    missing_ids = [
        id_ for id_ in dataset.ids if str(id_) not in pathway_by_id
    ]

    if missing_ids:
        print(
            f"Classifying NP pathway for {len(missing_ids)} molecules "
            f"not found in cache ({cache_path})..."
        )
        id_to_smiles = dict(zip(dataset.ids, dataset.smiles))
        smiles_to_classify = [id_to_smiles[id_] for id_ in missing_ids]

        pipeline = NPClassifierPipeline()
        results = pipeline.predict(smiles_to_classify)

        for id_, result in zip(missing_ids, results):
            pathway = result.get("pathway")
            pathway_by_id[str(id_)] = pathway[0] if pathway else None

        pd.DataFrame(
            {"ids": list(pathway_by_id.keys()),
             "np_pathway": list(pathway_by_id.values())}
        ).to_csv(cache_path, index=False)
        print(f"Cached NP pathway classification: {cache_path}")
    else:
        print(f"NP pathway classification loaded from cache: {cache_path}")

    return np.array(
        [pathway_by_id.get(str(id_)) for id_ in dataset.ids]
    )


def exclude_np_pathways(dataset, pathways_to_exclude, dataset_path,
                         cache_dir="checkpoints/cache"):
    """
    Drop every molecule whose NPClassifier pathway is in
    `pathways_to_exclude` (e.g. ["Terpenoids"]). No-op if the list is
    empty/None.
    """
    if not pathways_to_exclude:
        return dataset

    np_pathways = classify_np_pathways(dataset, dataset_path, cache_dir)
    keep_mask = ~np.isin(np_pathways, pathways_to_exclude)
    dropped = int((~keep_mask).sum())

    print(
        f"Excluding pathways {pathways_to_exclude}: "
        f"dropping {dropped} molecules"
    )

    keep_indices = np.where(keep_mask)[0]
    return dataset.select_to_split(keep_indices)
