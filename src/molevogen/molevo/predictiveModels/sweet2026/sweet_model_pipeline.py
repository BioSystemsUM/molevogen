import os
import json
import argparse
import hashlib
import yaml

# Anchored to this file's own folder (sweet2026/) so that "checkpoints/"
# always lands in sweet2026/checkpoints/ regardless of which directory the
# script happened to be launched from — launching from elsewhere used to
# silently write a second, orphaned checkpoints/ tree there.
#
# This used to be dirname(dirname(__file__)), from when the file lived in
# manual/scripts/ and manual/ was the base. The file now sits at the root of
# sweet2026/, so that extra dirname would point at predictiveModels/.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_config_early():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    # parse_known_args: this module is also imported by automl_pipeline.py,
    # which has its own extra CLI flags (e.g. --resume).
    args, _ = parser.parse_known_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # dataset_path in the configs is written relative to wherever the author
    # happened to be running the script from (some assume manual/, some
    # scripts/, some configs/ — hence the mismatched "../.." vs "../../../"
    # across the yaml files). Resolve it relative to the config file itself
    # instead, so it works the same no matter which directory you launch from.
    dataset_path = cfg.get("dataset_path")
    if dataset_path and not os.path.isabs(dataset_path):
        config_dir = os.path.dirname(os.path.abspath(args.config))
        cfg["dataset_path"] = os.path.normpath(os.path.join(config_dir, dataset_path))

    return cfg

_early_config = _load_config_early()

_cpu = str(_early_config.get("cpu", 4))
_gpu = str(_early_config.get("gpu", ""))

os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
os.environ["OMP_NUM_THREADS"] = _cpu
os.environ["OPENBLAS_NUM_THREADS"] = _cpu
os.environ["MKL_NUM_THREADS"] = _cpu
os.environ["NUMEXPR_NUM_THREADS"] = _cpu

print(f"CPU threads: {_cpu} | GPU: '{_gpu}' (empty = none)")

import pandas as pd
import numpy as np

from copy import deepcopy
from rdkit.Chem import SanitizeMol

from datetime import datetime


from deepmol.loaders import CSVLoader
from deepmol.standardizer import ChEMBLStandardizer
from deepmol.compound_featurization import TwoDimensionDescriptors, MorganFingerprint
from deepmol.splitters import SimilaritySplitter, SingletaskStratifiedSplitter
from deepmol.parameter_optimization import HyperparameterOptimizerCV, HyperparameterOptimizerValidation
from sklearn.ensemble import RandomForestClassifier
from deepmol.models import SklearnModel
from deepmol.metrics import Metric
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    recall_score, precision_score, balanced_accuracy_score,
    average_precision_score
)

DEFAULT_METRICS = [
    Metric(roc_auc_score),
    Metric(balanced_accuracy_score),
    Metric(f1_score),
    Metric(recall_score),
    Metric(precision_score),
    Metric(accuracy_score),
    Metric(average_precision_score)
]



#######################################################################
# Helpers
#######################################################################

def _deduplicate_structures(dataset):
    """
    Collapse rows that become the exact same structure after standardization
    (e.g. different salts/protonation states of the same parent compound
    that carried distinct InChIKeys pre-standardization — same SMILES,
    different ids). Keeps one row per unique standardized SMILES.
    Groups where the label disagrees across duplicates are dropped
    entirely (ambiguous ground truth) rather than guessing which is right.
    """
    smiles = np.asarray(dataset.smiles)
    labels = np.asarray(dataset.y).astype(float).ravel()

    groups = {}
    for i, smi in enumerate(smiles):
        groups.setdefault(smi, []).append(i)

    keep_indices = []
    removed_duplicate_rows = 0
    inconsistent_groups = 0
    removed_inconsistent_rows = 0

    for idxs in groups.values():
        if len(idxs) == 1:
            keep_indices.append(idxs[0])
            continue
        if len(set(labels[idxs])) > 1:
            inconsistent_groups += 1
            removed_inconsistent_rows += len(idxs)
            continue
        keep_indices.append(idxs[0])
        removed_duplicate_rows += len(idxs) - 1

    keep_indices = np.sort(np.array(keep_indices, dtype=int))
    print(
        f"Deduplicating standardized structures: {len(dataset)} -> "
        f"{len(keep_indices)} rows (-{removed_duplicate_rows} duplicate "
        f"rows collapsed to 1, -{removed_inconsistent_rows} rows dropped "
        f"from {inconsistent_groups} groups with inconsistent 'sweet' labels)"
    )
    return dataset.select_to_split(keep_indices)


def _sanitize_mols(dataset):
    """Sanitize the molecules in place, returning the list of mols, some of
    which may be None."""
    fixed_mols = []
    for mol in dataset.mols:
        if mol is not None:
            try:
                SanitizeMol(mol)
                fixed_mols.append(mol)
            except Exception:
                fixed_mols.append(None)
        else:
            fixed_mols.append(None)
    dataset._mols = np.array(fixed_mols)
    return dataset


#######################################################################
# Pipeline Steps
#######################################################################

def load_dataset(dataset_path, smiles_field, id_field, labels_fields):
    print("Loading dataset...")
    loader = CSVLoader(
        dataset_path=dataset_path,
        smiles_field=smiles_field,
        id_field=id_field,
        labels_fields=labels_fields,
        mode="classification"
    )
    df = loader.create_dataset()
    print(f"Loaded: {len(df)} molecules")
    return df


def standardize(df, dataset_path, cache_dir="checkpoints/cache", standardizer_name="chembl"):
    """Standardizes the dataset, caching the result so reruns are instant."""
    os.makedirs(cache_dir, exist_ok=True)

    dataset_basename = os.path.splitext(os.path.basename(dataset_path))[0]
    cache_path = f"{cache_dir}/{dataset_basename}_standardized_{standardizer_name}.csv"

    if os.path.exists(cache_path):
        print(f"Found cached standardized dataset: {cache_path}")

        # Detect actual column names in the cached file (robust to naming changes)
        header = pd.read_csv(cache_path, nrows=0).columns.tolist()
        label_col = "y" if "y" in header else ("sweet" if "sweet" in header else header[-1])
        id_col = "ids" if "ids" in header else "inchikey"
        smiles_col = "smiles" if "smiles" in header else "canon_smiles"

        loader = CSVLoader(
            dataset_path=cache_path,
            smiles_field=smiles_col,
            id_field=id_col,
            labels_fields=[label_col],
            mode="classification"
        )
        dataset = loader.create_dataset()
        print(f"Loaded from cache: {len(dataset)} molecules")
    else:
        print(f"No cache found. Standardizing with {standardizer_name}...")
        dataset = deepcopy(df)

        if standardizer_name == "chembl":
            ChEMBLStandardizer().standardize(dataset, inplace=True)
        else:
            raise ValueError(f"Unknown standardizer: {standardizer_name}")

        # Fix ring info right after standardization, before caching, so the
        # cached CSV (and anything downstream) is already clean.
        print("Fixing ring info post-standardization...")
        dataset = _sanitize_mols(dataset)
        print(f"Mols after fix: {sum(1 for m in dataset._mols if m is not None):,}")

        dataset.to_csv(cache_path)
        print(f"Standardized and cached: {len(dataset)} molecules → {cache_path}")

    # Applied after the cache branch either way, so it always reflects the
    # current dedup logic without needing to invalidate old cache files —
    # the cache itself keeps storing the full (non-deduped) standardized set.
    dataset = _deduplicate_structures(dataset)

    return dataset


def featurize(dataset, dataset_path, cache_dir="checkpoints/cache", featurizer_name="2d_descriptors", featurizer_params=None, n_jobs=4):
    os.makedirs(cache_dir, exist_ok=True)
    featurizer_params = featurizer_params or {}

    dataset_basename = os.path.splitext(os.path.basename(dataset_path))[0]
    cache_X       = f"{cache_dir}/{dataset_basename}_features_{featurizer_name}_X.npy"
    cache_y       = f"{cache_dir}/{dataset_basename}_features_{featurizer_name}_y.npy"
    cache_indices = f"{cache_dir}/{dataset_basename}_features_{featurizer_name}_indices.npy"

    if os.path.exists(cache_X) and os.path.exists(cache_y):
        print(f"Found cached features: {cache_X}")
        X = np.load(cache_X, allow_pickle=True)
        y = np.load(cache_y, allow_pickle=True)

        dataset_2d = deepcopy(dataset)

        # Align dataset with cached features if there's a mismatch
        if len(dataset_2d._mols) != len(y):
            print(f"  Aligning dataset: {len(dataset_2d._mols)} mols → {len(y)} (matching cached features)")
            if os.path.exists(cache_indices):
                valid_indices = np.load(cache_indices, allow_pickle=True)
                dataset_2d._mols = dataset_2d._mols[valid_indices]
                if dataset_2d._ids is not None:
                    dataset_2d._ids = dataset_2d._ids[valid_indices]
            else:
                # fallback to simple truncation if no indices are available
                dataset_2d._mols = dataset_2d._mols[:len(y)]
                if dataset_2d._ids is not None:
                    dataset_2d._ids = dataset_2d._ids[:len(y)]

        dataset_2d._X = X
        dataset_2d._y = y
        print(f"Loaded from cache: {dataset_2d.X.shape}")

    else:
        print(f"No cache found. Featurizing with {featurizer_name}...")
        original_ids = list(dataset.ids)
        dataset_2d = deepcopy(dataset)
        dataset_2d = _sanitize_mols(dataset_2d)

        if featurizer_name == "2d_descriptors":
            TwoDimensionDescriptors(n_jobs=n_jobs, **featurizer_params).featurize(dataset_2d, inplace=True)
        elif featurizer_name in ("morgan", "morgan_fingerprints"):
            MorganFingerprint(n_jobs=n_jobs, **featurizer_params).featurize(dataset_2d, inplace=True)
        else:
            raise ValueError(f"Unknown featurizer: {featurizer_name}")

        # featurize(inplace=True) already drops molecules that fail to
        # featurize, so dataset_2d's own indices are just 0..N-1 in its own
        # (already-shrunk) index space — not indices into the pre-featurize
        # `dataset`. Map survivors back to `dataset`'s indices by id (this
        # is what gets cached and later reused by the cache-hit branch
        # above to realign a freshly-loaded `dataset` — if these indices
        # are wrong, every subsequent cache-hit run silently keeps the
        # wrong molecules from that point on).
        surviving_ids = set(dataset_2d.ids)
        valid_indices = np.array(
            [i for i, id_ in enumerate(original_ids) if id_ in surviving_ids]
        )

        np.save(cache_X, dataset_2d.X)
        np.save(cache_y, dataset_2d.y)
        np.save(cache_indices, valid_indices)
        print(f"Featurized and cached: {dataset_2d.X.shape} → {cache_X}")

    return dataset_2d


def _split_cache_path(dataset_path, split_config, cache_dir):
    """
    Build the cache key from the dataset and the split parameters, leaving the
    featurizer out.

    The partition produced by SimilaritySplitter does not depend on X: the
    splitter computes its own fingerprints from the mols and never reads
    dataset_2d.X. A run using 2D descriptors and a run using Morgan therefore
    have to produce the same partition for the same dataset and split config,
    and they should, since that is what makes a same-split, different-featurizer
    comparison fair rather than confounded by differing partitions.
    """
    basename = os.path.splitext(os.path.basename(dataset_path))[0]
    split_hash = hashlib.sha256(json.dumps(split_config, sort_keys=True).encode()).hexdigest()[:12]
    return f"{cache_dir}/{basename}_split_{split_config['type']}_{split_hash}_ids.json"


def _load_cached_split(dataset_2d, dataset_path, split_config, cache_dir):
    """
    Rebuild train, valid and test from a cached partition when one already
    exists for this dataset and split config, instead of running the splitter
    again.

    The rebuild matches on id rather than position, because the order and size
    of dataset_2d can vary slightly between featurizers that fail on different
    molecules. This guarantees an identical partition across runs rather than
    relying on the splitter staying deterministic.
    """
    cache_path = _split_cache_path(dataset_path, split_config, cache_dir)
    if not os.path.exists(cache_path):
        return None, cache_path

    with open(cache_path) as f:
        cached_ids = json.load(f)

    id_to_pos = {str(id_): i for i, id_ in enumerate(dataset_2d.ids)}

    def build(id_list, name):
        if not id_list:
            return None
        positions = [id_to_pos[i] for i in id_list if i in id_to_pos]
        missing = len(id_list) - len(positions)
        if missing:
            print(f"  [split cache] {missing}/{len(id_list)} cached {name} ids not in current "
                  f"dataset (featurizer dropped different molecules?) — using the {len(positions)} that matched.")
        return dataset_2d.select_to_split(positions)

    print(f"Found cached split: {cache_path}")
    return (build(cached_ids["train"], "train"),
            build(cached_ids.get("valid"), "valid"),
            build(cached_ids["test"], "test")), cache_path


def _save_split_cache(train_dataset, valid_dataset, test_dataset, cache_path):
    payload = {
        "train": [str(i) for i in train_dataset.ids],
        "valid": [str(i) for i in valid_dataset.ids] if valid_dataset is not None and len(valid_dataset) > 0 else [],
        "test": [str(i) for i in test_dataset.ids],
    }
    with open(cache_path, "w") as f:
        json.dump(payload, f)
    print(f"Cached split → {cache_path}")


def split_dataset(dataset_2d, split_config, output_dir, save_npy=True, dataset_path=None, cache_dir=None):
    """
    split_config example:
        {"type": "similarity", "frac_train": 0.8, "frac_valid": 0.0, "frac_test": 0.2,
         "homogenous_threshold": 0.9}
        {"type": "stratified", "frac_train": 0.7, "frac_valid": 0.15, "frac_test": 0.15}

    When dataset_path and cache_dir are given, the partition is cached under
    the pair (dataset, split_config): the first run with that combination
    computes and stores it, and every later run reuses it verbatim. This
    guarantees an identical partition rather than merely verifying one after
    the fact.
    """
    split_type = split_config["type"]

    cached, cache_path = (None, None)
    if dataset_path and cache_dir:
        cached, cache_path = _load_cached_split(dataset_2d, dataset_path, split_config, cache_dir)

    if cached is not None:
        train_dataset, valid_dataset, test_dataset = cached
    else:
        print(f"No cached split found. Splitting with '{split_type}' splitter...")
        dataset_2d._mols = np.array(dataset_2d._mols)

        if split_type == "similarity":
            # NOTE on reproducibility: SimilaritySplitter.split() (deepmol
            # splitters.py) accepts `seed` for API consistency with the other
            # splitters but never actually uses it internally — checked the
            # source, `_split_fingerprints` picks the next molecule with
            # np.argmin/np.argmax, no np.random call anywhere. So the
            # algorithm itself is deterministic given the same input order —
            # the split cache above is what turns that "should be
            # deterministic" into "guaranteed identical", regardless of
            # whether that holds in every deepmol version.
            # The splitter's own fingerprint, used only to measure similarity:
            # it is independent of the featurizer the model trains on.
            # deepmol's default is atom_pair (hashed, 2048 bits, nBitsPerEntry=4,
            # maxLength=30); "morgan" would be 1024 bits, r=2.
            fingerprint_type = split_config.get("fingerprint_type", "atom_pair")
            print(f"  similarity split: fingerprint={fingerprint_type}, "
                  f"homogenous_threshold="
                  f"{split_config.get('homogenous_threshold', 0.9)}")
            splitter = SimilaritySplitter()
            train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(
                dataset_2d,
                frac_train=split_config["frac_train"],
                frac_valid=split_config.get("frac_valid", 0.0),
                frac_test=split_config["frac_test"],
                fingerprint_type=fingerprint_type,
                homogenous_threshold=split_config.get("homogenous_threshold", 0.9),
                seed=split_config.get("seed", 42),
            )
        elif split_type == "stratified":
            splitter = SingletaskStratifiedSplitter()
            train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(
                dataset_2d,
                frac_train=split_config["frac_train"],
                frac_valid=split_config.get("frac_valid", 0.0),
                frac_test=split_config["frac_test"],
                seed=split_config.get("seed", 42),
            )
        else:
            raise ValueError(f"Unknown split type: {split_type}")

        if cache_path:
            _save_split_cache(train_dataset, valid_dataset, test_dataset, cache_path)

    train_dataset.to_csv(f"{output_dir}/train_dataset.csv")
    test_dataset.to_csv(f"{output_dir}/test_dataset.csv")

    if save_npy:
        np.save(f"{output_dir}/train_X.npy", train_dataset.X)
        np.save(f"{output_dir}/train_y.npy", train_dataset.y)
        np.save(f"{output_dir}/test_X.npy", test_dataset.X)
        np.save(f"{output_dir}/test_y.npy", test_dataset.y)

    if valid_dataset is not None and len(valid_dataset) > 0:
        valid_dataset.to_csv(f"{output_dir}/valid_dataset.csv")
        if save_npy:
            np.save(f"{output_dir}/valid_X.npy", valid_dataset.X)
            np.save(f"{output_dir}/valid_y.npy", valid_dataset.y)
        print(f"Train: {len(train_dataset):,} | Valid: {len(valid_dataset):,} | Test: {len(test_dataset):,}")
    else:
        print(f"Train: {len(train_dataset):,} | Test: {len(test_dataset):,}")

    _write_split_fingerprint(train_dataset, valid_dataset, test_dataset, output_dir)

    return train_dataset, valid_dataset, test_dataset


def _write_split_fingerprint(train_dataset, valid_dataset, test_dataset, output_dir):
    """
    Write a hash of each split's ids, the inchikeys, to
    split_fingerprint.json.

    This does not prevent a different split. It makes it possible to confirm
    afterwards, without reopening the full *_dataset.csv files, whether two
    runs produced exactly the same train, valid and test partition. That
    serves both to compare 2D descriptors against Morgan on the same split
    with confidence, and to detect a change between two supposedly identical
    runs, such as an invalidated cache or an edit to the deduplication code.
    """
    def ids_hash(dataset):
        if dataset is None or len(dataset) == 0:
            return None
        return hashlib.sha256("\n".join(sorted(map(str, dataset.ids))).encode()).hexdigest()[:16]

    fingerprint = {
        "train": ids_hash(train_dataset),
        "valid": ids_hash(valid_dataset),
        "test": ids_hash(test_dataset),
        "train_size": len(train_dataset),
        "valid_size": len(valid_dataset) if valid_dataset is not None else 0,
        "test_size": len(test_dataset),
    }
    with open(f"{output_dir}/split_fingerprint.json", "w") as f:
        json.dump(fingerprint, f, indent=2)
    print(f"Split fingerprint: train={fingerprint['train']} valid={fingerprint['valid']} test={fingerprint['test']}")


# Stable colors per source and human-readable featurizer names, so the
# by-source plots below stay visually consistent across runs.
SOURCE_COLORS = {
    "DeepSweet": "steelblue",
    "GoldTaste": "firebrick",
    "FooDB": "goldenrod",
}
DEFAULT_SOURCE_COLOR = "gray"
FEATURIZER_LABELS = {
    "2d_descriptors": "2D Descriptors",
    "morgan": "Morgan Fingerprints",
    "morgan_fingerprints": "Morgan Fingerprints",
}


def _load_source_map(dataset_path, id_field):
    """
    Reads {id_field: source} from the raw dataset CSV (e.g. "DeepSweet",
    "GoldTaste", "FooDB" in merged_filtered.csv) so the t-SNE plots below can
    color by data origin. Returns None if the dataset has no "source" column
    (older/other datasets), in which case the by-source plots are skipped.
    """
    header = pd.read_csv(dataset_path, nrows=0).columns.tolist()
    if "source" not in header or id_field not in header:
        return None
    raw = pd.read_csv(dataset_path, usecols=[id_field, "source"])
    return dict(zip(raw[id_field], raw["source"]))


def run_tsne_diagnostics(train_dataset, valid_dataset, test_dataset, output_dir,
                          dataset_path, id_field, featurizer_name):
    """
    Run t-SNE after the split rather than over the complete dataset
    beforehand.

    Embedding the dataset before splitting mixes train and test
    indistinguishably and gives no way to judge whether the test set is well
    distributed or structurally distinct from train, which matters above all
    under SimilaritySplitter. The embedding is computed once, since that is
    the expensive part at Morgan's 2048 dimensions, and reused for all three
    plots instead of each recomputing its own.

      - tsne_output.png       : colored by split, train, valid or test.
      - tsne_by_source.png    : colored by data provenance, the "source"
                                column of the dataset, for example DeepSweet,
                                GoldTaste or FooDB. Omitted when the dataset
                                has no such column.
      - tsne_by_source_sweet.png : provenance as color, sweet or not sweet as
                                marker.
    """
    from sklearn.manifold import TSNE as SkTSNE
    import matplotlib.pyplot as plt

    splits = [("Train", train_dataset), ("Valid", valid_dataset), ("Test", test_dataset)]
    splits = [(name, ds) for name, ds in splits if ds is not None and len(ds) > 0]

    print(f"Running t-SNE ({' + '.join(f'{name.lower()}={len(ds):,}' for name, ds in splits)})...")
    X_all = np.vstack([ds.X for _, ds in splits])
    split_labels = np.concatenate([[name] * len(ds) for name, ds in splits])
    ids_all = np.concatenate([np.asarray(ds.ids) for _, ds in splits])
    sweet_all = np.concatenate([np.asarray(ds.y).ravel() for _, ds in splits])

    print(f"  {X_all.shape[0]:,} points, {X_all.shape[1]} dims...")
    embeddings = SkTSNE(n_components=2, random_state=42).fit_transform(X_all)

    featurizer_label = FEATURIZER_LABELS.get(featurizer_name, featurizer_name)

    # --- by split ---
    colors = {"Train": "steelblue", "Valid": "goldenrod", "Test": "firebrick"}
    sizes = {"Train": 4, "Valid": 6, "Test": 6}
    alphas = {"Train": 0.4, "Valid": 0.7, "Test": 0.7}
    fig, ax = plt.subplots(figsize=(9, 8))
    for name in [n for n, _ in splits]:
        mask = split_labels == name
        ax.scatter(
            embeddings[mask, 0], embeddings[mask, 1],
            c=colors[name], s=sizes[name], alpha=alphas[name], label=f"{name} (n={mask.sum()})",
        )
    ax.legend(markerscale=2)
    ax.set_title(f"t-SNE — {featurizer_label} (post-split) — train/valid/test")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/tsne_output.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"t-SNE saved to {output_dir}/tsne_output.png")

    # --- by source (+ sweet/non-sweet) ---
    source_by_id = _load_source_map(dataset_path, id_field)
    if source_by_id is None:
        print("No 'source' column in dataset — skipping by-source t-SNE plots.")
        return
    sources_all = np.array([source_by_id.get(i, "Unknown") for i in ids_all])

    fig, ax = plt.subplots(figsize=(9, 8))
    for name in sorted(set(sources_all), key=lambda s: -np.sum(sources_all == s)):
        mask = sources_all == name
        ax.scatter(
            embeddings[mask, 0], embeddings[mask, 1],
            c=SOURCE_COLORS.get(name, DEFAULT_SOURCE_COLOR), s=5, alpha=0.5,
            label=f"{name} (n={mask.sum()})",
        )
    ax.legend(markerscale=2)
    ax.set_title(f"t-SNE — {featurizer_label} (post-split) — by data source")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/tsne_by_source.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"t-SNE saved to {output_dir}/tsne_by_source.png")

    fig, ax = plt.subplots(figsize=(9, 8))
    # Non-sweet ("x") first as background, sweet ("o") on top so it isn't
    # buried under mostly-non-sweet sources (e.g. DeepSweet).
    for name in sorted(set(sources_all), key=lambda s: -np.sum(sources_all == s)):
        color = SOURCE_COLORS.get(name, DEFAULT_SOURCE_COLOR)
        source_mask = sources_all == name
        for sweet_val, marker, alpha, size, label_suffix in [
            (0.0, "x", 0.35, 10, "non-sweet"),
            (1.0, "o", 0.3, 6, "sweet"),
        ]:
            mask = source_mask & (sweet_all == sweet_val)
            if not mask.any():
                continue
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                c=color, marker=marker, s=size, alpha=alpha,
                linewidths=0.7 if marker == "x" else 0,
                label=f"{name} — {label_suffix} (n={mask.sum()})",
            )
    ax.legend(markerscale=2, fontsize=8)
    ax.set_title(f"t-SNE — {featurizer_label} (post-split) — source × sweet/non-sweet")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/tsne_by_source_sweet.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"t-SNE saved to {output_dir}/tsne_by_source_sweet.png")


def train_model(train_dataset, model_config, output_dir, n_jobs=4):
    print(f"Training Random Forest (n_jobs={n_jobs})...")
    rf = SklearnModel(
        model=RandomForestClassifier(
            n_estimators=model_config.get("n_estimators", 100),
            class_weight=model_config.get("class_weight", "balanced"),
            max_depth=model_config.get("max_depth", 10),
            min_samples_leaf=model_config.get("min_samples_leaf", 5),
            min_samples_split=model_config.get("min_samples_split", 10),
            n_jobs=n_jobs,
            random_state=model_config.get("random_state", 42),
        ),
        mode="classification"
    )
    rf.fit(train_dataset)
    rf.save(f"{output_dir}/rf_model")
    print("Model trained and saved.")
    return rf


def tune_hyperparameters_cv(train_dataset, tuning_config, output_dir, n_jobs=4):
    """Hyperparameter search using k-fold cross-validation (no separate validation set needed)."""
    cv = tuning_config.get("cv_folds", 5)
    n_iter_search = tuning_config.get("n_iter_search", 10)
    metric_fn = globals().get(tuning_config.get("metric", "roc_auc_score"), roc_auc_score)
    params_dict = dict(tuning_config["params_dict"])
    params_dict.setdefault("n_jobs", [n_jobs])

    print(f"Running {cv}-fold CV hyperparameter search ({n_iter_search} iterations, n_jobs={n_jobs})...")
    optimizer = HyperparameterOptimizerCV(
        RandomForestClassifier,
        metric=Metric(metric_fn),
        maximize_metric=True,
        cv=cv,
        n_iter_search=n_iter_search,
        params_dict=params_dict,
        model_type="sklearn",
    )
    best_model, best_hyperparams, all_results = optimizer.fit(train_dataset=train_dataset)

    print(f"Best hyperparameters: {best_hyperparams}")
    best_model.save(f"{output_dir}/rf_model")
    with open(f"{output_dir}/best_hyperparams.json", "w") as f:
        json.dump(best_hyperparams, f, indent=2)

    cv_results_df = pd.DataFrame(all_results)
    cv_results_df = cv_results_df.sort_values("rank_test_score")
    cv_results_df.to_csv(f"{output_dir}/cv_all_results.csv", index=False)
    print(f"\nSaved {len(cv_results_df)} combinations tested in cv_all_results.csv")

    return best_model


def tune_hyperparameters_validation(train_dataset, valid_dataset, tuning_config, output_dir, n_jobs=4):
    """Hyperparameter search using a fixed validation set (requires frac_valid > 0 in the split)."""
    if valid_dataset is None or len(valid_dataset) == 0:
        raise ValueError(
            "Validation-based tuning requires a validation set. "
            "Set 'frac_valid' > 0 in the split config (e.g. 70/15/15)."
        )

    n_iter_search = tuning_config.get("n_iter_search", 10)
    metric_fn = globals().get(tuning_config.get("metric", "roc_auc_score"), roc_auc_score)
    params_dict = dict(tuning_config["params_dict"])
    params_dict.setdefault("n_jobs", [n_jobs])

    print(f"Running validation-set hyperparameter search ({n_iter_search} iterations, n_jobs={n_jobs})...")
    optimizer = HyperparameterOptimizerValidation(
        RandomForestClassifier,
        metric=Metric(metric_fn),
        maximize_metric=True,
        n_iter_search=n_iter_search,
        params_dict=params_dict,
        model_type="sklearn",
    )
    best_model, best_hyperparams, all_results = optimizer.fit(
        train_dataset=train_dataset, valid_dataset=valid_dataset
    )

    print(f"Best hyperparameters: {best_hyperparams}")
    best_model.save(f"{output_dir}/rf_model")
    with open(f"{output_dir}/best_hyperparams.json", "w") as f:
        json.dump(best_hyperparams, f, indent=2)

    results_df = pd.DataFrame(
        list(all_results.items()), columns=["hyperparameters", "validation_score"]
    ).sort_values("validation_score", ascending=False)
    results_df.to_csv(f"{output_dir}/validation_all_results.csv", index=False)
    print(f"\nSaved {len(results_df)} combinations tested in validation_all_results.csv")

    return best_model


PROBA_METRIC_NAMES = {"roc_auc_score", "average_precision_score"}

def _get_proba_pos(model, dataset):
    preds = np.asarray(model.predict(dataset))

    if preds.ndim == 2 and preds.shape[1] >= 2:
        return preds[:, 1]

    # predict returned 1D labels, so take the probabilities from the
    # underlying sklearn estimator.
    underlying = getattr(model, "model", None)
    if underlying is not None and hasattr(underlying, "predict_proba"):
        return underlying.predict_proba(dataset.X)[:, 1]

    raise ValueError(
        f"Could not obtain probabilities: predict returned shape {preds.shape} "
        "and the model exposes no reachable predict_proba."
    )

def evaluate_model(model, train_dataset, test_dataset, output_dir, metrics=None,
                    n_jobs=4, cv_folds=5, threshold=0.5):
    metrics = metrics or DEFAULT_METRICS

    def _evaluate(dataset):
        proba_pos = _get_proba_pos(model, dataset)
        y_pred = (proba_pos >= threshold).astype(int)
        y_true = dataset.y

        results = {}
        for m in metrics:
            fn = m.metric
            if fn.__name__ in PROBA_METRIC_NAMES:
                results[fn.__name__] = fn(y_true, proba_pos)
            else:
                results[fn.__name__] = fn(y_true, y_pred)
        return results

    print(f"Evaluating on test set (threshold={threshold})...")
    metrics_test = _evaluate(test_dataset)

    print(f"Evaluating on train set (threshold={threshold})...")
    metrics_train = _evaluate(train_dataset)

    metrics_df = pd.DataFrame({
        "Metric": list(metrics_test.keys()),
        "Train":  [round(v, 4) for v in metrics_train.values()],
        "Test":   [round(v, 4) for v in metrics_test.values()],
    })
    metrics_df.to_csv(f"{output_dir}/metrics.csv", index=False)
    print("\nResults:")
    print(metrics_df.to_string(index=False))

    return metrics_df


#########################################################################
# Pipeline Runner
#########################################################################

def _describe_run(config):
    """
    Short, directory-name-safe summary of this run's featurizer and split, so
    that a checkpoint directory is more than an opaque timestamp: it reads
    "20260915_1130_morgan_similarity_th0.2" instead of "20260915_1130", and
    identifying a checkpoint no longer requires opening its config.json.
    """
    featurizer = config.get("featurizer", "2d_descriptors")
    featurizer_label = {
        "2d_descriptors": "2ddesc",
        "morgan": "morgan",
        "morgan_fingerprints": "morgan",
    }.get(featurizer, featurizer)

    split = config.get("split", {})
    split_type = split.get("type", "split")
    if split_type == "similarity":
        split_label = f"similarity_th{split.get('homogenous_threshold', 0.9)}"
    else:
        split_label = split_type

    return f"{featurizer_label}_{split_label}"


def run_pipeline(config):
    n_jobs = int(config.get("cpu", 4))
    cv_folds = config.get("tuning", {}).get("cv_folds", 5)
    run_id = f"{datetime.now():%Y%m%d_%H%M}_{_describe_run(config)}"

    output_dir = os.path.join(_BASE_DIR, "checkpoints", run_id)
    cache_dir = os.path.join(_BASE_DIR, "checkpoints", "cache")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Run: {run_id}")


    print("Creating output dir:", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print("Exists after mkdir?", os.path.exists(output_dir))
        

    with open(f"{output_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    df = load_dataset(
        config["dataset_path"], config["smiles_field"],
        config["id_field"], [config["label_field"]]
    )

    dataset = standardize(
        df, config["dataset_path"],
        cache_dir=cache_dir,
        standardizer_name=config.get("standardizer", "chembl")
    )

    dataset_2d = featurize(
        dataset, config["dataset_path"],
        cache_dir=cache_dir,
        featurizer_name=config.get("featurizer", "2d_descriptors"),
        featurizer_params=config.get("featurizer_params", {}),
        n_jobs=n_jobs,
    )

    train_dataset, valid_dataset, test_dataset = split_dataset(
        dataset_2d, config["split"], output_dir,
        dataset_path=config["dataset_path"], cache_dir=cache_dir,
    )

    # t-SNE corre DEPOIS do split (train/valid/test + por origem dos dados).
    if config.get("run_tsne", True):
        run_tsne_diagnostics(
            train_dataset, valid_dataset, test_dataset, output_dir,
            dataset_path=config["dataset_path"], id_field=config["id_field"],
            featurizer_name=config.get("featurizer", "2d_descriptors"),
        )

    tuning_mode = config.get("hyperparameter_search", None)  # None | "cv" | "validation"

    if tuning_mode == "cv":
        model = tune_hyperparameters_cv(train_dataset, config["tuning"], output_dir, n_jobs=n_jobs)
    elif tuning_mode == "validation":
        model = tune_hyperparameters_validation(train_dataset, valid_dataset, config["tuning"], output_dir, n_jobs=n_jobs)
    else:
        model = train_model(train_dataset, config.get("model", {}), output_dir, n_jobs=n_jobs)

    evaluate_model(
        model, train_dataset, test_dataset, output_dir,
        n_jobs=n_jobs, cv_folds=cv_folds,
        threshold=config.get("classification_threshold", 0.5)
    )

    print(f"\nAll saved to {output_dir}/")
    return output_dir


if __name__ == "__main__":
    run_pipeline(_early_config)