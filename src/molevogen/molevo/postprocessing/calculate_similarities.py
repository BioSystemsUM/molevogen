#!/usr/bin/env python3
"""
molevogen.molevo.postprocessing.calculate_similarities

Compute maximum Tanimoto similarity between generated molecules and any number of
reference SMILES datasets (e.g. known actives, training sets).

Usage
-----
    python -m molevogen.molevo.postprocessing.calculate_similarities \\
        input.csv output.csv \\
        --ref mtb=/path/to/mtb.smi \\
        --ref guacamol=/path/to/guacamol.smi \\
        [--chunk-size 50000] \\
        [--smiles-col SMILES]

Each ``--ref name=path`` pair adds a ``max_similarity_<name>`` column to the
output CSV.  Large reference files are processed in chunks to keep memory use
bounded.
"""

import argparse
import gc
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('similarity_calculation.log'),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fingerprint helpers
# ---------------------------------------------------------------------------

_morgan_gen = None  # module-level singleton to avoid recreating the generator


def _get_morgan_gen():
    global _morgan_gen
    if _morgan_gen is None:
        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _morgan_gen


def calculate_morgan_fingerprints(smiles_list, batch_size=1000, desc='Processing'):
    """Return (fingerprints, valid_indices) for a list of SMILES strings."""
    logger = logging.getLogger(__name__)
    morgan_gen = _get_morgan_gen()

    fingerprints, valid_indices = [], []
    invalid_count = 0

    for i in tqdm(range(0, len(smiles_list), batch_size), desc=desc):
        batch = smiles_list[i:i + batch_size]
        for j, smi in enumerate(batch):
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    fingerprints.append(morgan_gen.GetFingerprint(mol))
                    valid_indices.append(i + j)
                else:
                    invalid_count += 1
            except Exception:
                invalid_count += 1

        if (i // batch_size) % 10 == 0:
            gc.collect()

    success_rate = len(fingerprints) / len(smiles_list) * 100 if smiles_list else 0
    logger.info(
        f'Fingerprints: {len(fingerprints):,} valid ({success_rate:.1f}%); '
        f'{invalid_count:,} invalid'
    )
    return fingerprints, valid_indices


def calculate_max_similarity(query_fps, reference_fps, ref_batch_size=500, desc='Similarities'):
    """Return per-query maximum Tanimoto similarity to reference_fps."""
    max_similarities = []
    for query_fp in tqdm(query_fps, desc=desc):
        max_sim = 0.0
        for j in range(0, len(reference_fps), ref_batch_size):
            batch_sims = DataStructs.BulkTanimotoSimilarity(
                query_fp, reference_fps[j:j + ref_batch_size]
            )
            if batch_sims:
                max_sim = max(max_sim, max(batch_sims))
        max_similarities.append(max_sim)
    return max_similarities


# ---------------------------------------------------------------------------
# Per-reference processing (chunked for large files)
# ---------------------------------------------------------------------------

def process_reference_similarities(query_fps, ref_path, name, logger, chunk_size=50_000):
    """
    Compute max Tanimoto similarity of each query molecule to a reference SMILES
    file, processing the reference in chunks to bound memory use.

    Parameters
    ----------
    query_fps : list
        Morgan fingerprints for the query molecules.
    ref_path : str
        Path to a plain-text SMILES file (one SMILES per line).
    name : str
        Short label used in log messages and the output column name.
    logger : logging.Logger
    chunk_size : int
        Number of reference molecules to load per chunk.

    Returns
    -------
    list[float]  — one value per query molecule.
    """
    logger.info('=' * 60)
    logger.info(f'{name} similarity analysis ({ref_path})')
    logger.info('=' * 60)

    max_similarities = [0.0] * len(query_fps)

    with open(ref_path) as fh:
        total_lines = sum(1 for line in fh if line.strip() and not line.startswith('#'))
    logger.info(f'{name}: {total_lines:,} reference molecules, chunk size {chunk_size:,}')

    chunk_num = 0
    processed = 0
    chunk_smiles: list = []

    with open(ref_path) as fh:
        for line in fh:
            smi = line.strip()
            if not smi or smi.startswith('#'):
                continue
            chunk_smiles.append(smi)

            if len(chunk_smiles) >= chunk_size:
                chunk_num += 1
                processed += len(chunk_smiles)
                _update_similarities_from_chunk(
                    query_fps, chunk_smiles, max_similarities,
                    name, chunk_num, processed, total_lines, logger,
                )
                chunk_smiles = []

        # Final partial chunk
        if chunk_smiles:
            chunk_num += 1
            processed += len(chunk_smiles)
            _update_similarities_from_chunk(
                query_fps, chunk_smiles, max_similarities,
                name, chunk_num, processed, total_lines, logger,
            )

    _log_similarity_stats(max_similarities, name, logger)
    return max_similarities


def _update_similarities_from_chunk(query_fps, chunk_smiles, max_similarities,
                                    name, chunk_num, processed, total, logger):
    pct = processed / total * 100 if total else 0
    logger.info(f'{name} chunk {chunk_num}: {len(chunk_smiles):,} mols ({processed:,}/{total:,} = {pct:.1f}%)')

    chunk_fps, _ = calculate_morgan_fingerprints(
        chunk_smiles, batch_size=1000, desc=f'{name} chunk {chunk_num} fps'
    )
    if chunk_fps:
        chunk_sims = calculate_max_similarity(
            query_fps, chunk_fps, desc=f'{name} chunk {chunk_num} sims'
        )
        for i, sim in enumerate(chunk_sims):
            if sim > max_similarities[i]:
                max_similarities[i] = sim

    del chunk_fps
    gc.collect()


def _log_similarity_stats(similarities, name, logger):
    arr = np.array(similarities)
    logger.info(f'{name} similarities — mean: {arr.mean():.3f}  max: {arr.max():.3f}  '
                f'>0.9: {(arr > 0.9).sum():,}  >0.8: {(arr > 0.8).sum():,}  >0.7: {(arr > 0.7).sum():,}')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_ref(value: str):
    """Parse 'name=path' into (name, path)."""
    if '=' not in value:
        raise argparse.ArgumentTypeError(
            f"--ref must be in 'name=path' format, got: {value!r}"
        )
    name, _, path = value.partition('=')
    return name.strip(), path.strip()


def main():
    parser = argparse.ArgumentParser(
        description='Compute max Tanimoto similarity to one or more reference datasets.'
    )
    parser.add_argument('input_csv', help='Input CSV with a SMILES column')
    parser.add_argument('output_csv', help='Output CSV with max_similarity_<name> columns added')
    parser.add_argument(
        '--ref', metavar='name=path', action='append', dest='refs', type=_parse_ref,
        required=True,
        help='Reference dataset: name=path (repeatable, e.g. --ref mtb=mtb.smi)',
    )
    parser.add_argument('--chunk-size', type=int, default=50_000,
                        help='Reference molecules per chunk (default: 50000)')
    parser.add_argument('--smiles-col', default='SMILES',
                        help='Name of the SMILES column in input_csv (default: SMILES)')
    args = parser.parse_args()

    logger = setup_logging()
    logger.info('=' * 80)
    logger.info('Similarity Calculation')
    logger.info('=' * 80)
    logger.info(f'Input:      {args.input_csv}')
    logger.info(f'Output:     {args.output_csv}')
    logger.info(f'References: {[(n, p) for n, p in args.refs]}')
    logger.info(f'Chunk size: {args.chunk_size:,}')

    # Validate paths
    if not os.path.exists(args.input_csv):
        logger.error(f'Input file not found: {args.input_csv}')
        return 1
    for name, path in args.refs:
        if not os.path.exists(path):
            logger.error(f'Reference file not found ({name}): {path}')
            return 1

    # Load input
    try:
        df = pd.read_csv(args.input_csv)
    except Exception as exc:
        logger.error(f'Failed to load input CSV: {exc}')
        return 1

    if args.smiles_col not in df.columns:
        logger.error(f'Column {args.smiles_col!r} not found in {args.input_csv}')
        return 1
    logger.info(f'Loaded {len(df):,} molecules from {args.input_csv}')

    # Fingerprints for query molecules
    query_smiles = df[args.smiles_col].tolist()
    query_fps, valid_indices = calculate_morgan_fingerprints(
        query_smiles, batch_size=500, desc='Query fingerprints'
    )
    if not query_fps:
        logger.error('No valid fingerprints generated for query molecules')
        return 1

    # Initialise output columns
    for name, _ in args.refs:
        df[f'max_similarity_{name}'] = 0.0

    # Compute similarities for each reference
    for name, path in args.refs:
        t0 = time.time()
        sims = process_reference_similarities(query_fps, path, name, logger, args.chunk_size)
        for i, df_idx in enumerate(valid_indices):
            if i < len(sims):
                df.at[df_idx, f'max_similarity_{name}'] = sims[i]
        logger.info(f'{name} done in {time.time() - t0:.1f}s')

    # Save
    try:
        df.to_csv(args.output_csv, index=False)
        logger.info(f'Saved to {args.output_csv}')
    except Exception as exc:
        logger.error(f'Failed to save output: {exc}')
        return 1

    logger.info('Done.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
