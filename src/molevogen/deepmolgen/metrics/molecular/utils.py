from __future__ import annotations

from typing import Any, cast, Dict, List

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, QED

_Descriptors = cast(Any, Descriptors)


def smean(vals) -> float:
    """Safe mean — returns 0.0 when the list is empty."""
    return float(np.mean(vals)) if vals else 0.0


def sstd(vals) -> float:
    """Safe std — returns 0.0 when the list is empty."""
    return float(np.std(vals)) if vals else 0.0


def js_divergence(p_vals, q_vals, n_bins: int = 50) -> float:
    """Jensen-Shannon divergence (symmetric, ≥0) between two property distributions.
    Returns 0 for identical distributions, larger values for more different ones."""
    if not p_vals or not q_vals:
        return 0.0
    all_vals = list(p_vals) + list(q_vals)
    lo, hi = min(all_vals), max(all_vals)
    if lo == hi:
        return 0.0
    eps = 1e-10
    p_hist, _ = np.histogram(p_vals, bins=n_bins, range=(lo, hi))
    q_hist, _ = np.histogram(q_vals, bins=n_bins, range=(lo, hi))
    p = (p_hist + eps).astype(float)
    p /= p.sum()
    q = (q_hist + eps).astype(float)
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def calculate_mol_properties(smiles_list, include_sascore: bool = False) -> Dict[str, List[Any]]:
    """Compute molecular properties for a list of SMILES strings.

    Returns a dict with keys: ``mw``, ``logp``, ``qed``, ``lipinski_violations``,
    and optionally ``sascore`` when *include_sascore* is True.
    """
    props: Dict[str, List[Any]] = {"mw": [], "logp": [], "qed": [], "lipinski_violations": []}
    sascorer = None
    if include_sascore:
        props["sascore"] = []
        try:
            from molevogen.molevo.optimization import sascorer as _sc  # type: ignore[import]

            sascorer = _sc
        except ImportError:
            print("\t\t\tSAScore not available — skipping SAScore calculation")

    total = len(smiles_list)
    print(f"\t\t\tCalculating molecular properties for {total:,} molecules...")
    # Print progress at ~10 checkpoints for large lists
    log_every = max(1, total // 10) if total >= 10_000 else 0

    for idx, smi in enumerate(smiles_list):
        if log_every and (idx + 1) % log_every == 0:
            print(f"\t\t\t  properties: {idx + 1}/{total} ({100 * (idx + 1) // total}%)", end="\r")
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mw = rdMolDescriptors.CalcExactMolWt(mol)
            logp = _Descriptors.MolLogP(mol)
            props["mw"].append(mw)
            props["logp"].append(logp)
            props["qed"].append(QED.qed(mol))
            if sascorer is not None:
                try:
                    props["sascore"].append(sascorer.calculateScore(mol))
                except Exception:
                    pass  # a missing entry is better than biasing stats with 0.0
            violations = sum(
                [
                    mw > 500,
                    logp > 5,
                    _Descriptors.NumHDonors(mol) > 5,
                    _Descriptors.NumHAcceptors(mol) > 10,
                ]
            )
            props["lipinski_violations"].append(violations > 0)
        except Exception:
            continue

    print(f"\t\t\tCompleted property calculation for {len(props['mw']):,} valid molecules")
    return props


def generated_stats(props: Dict[str, List[Any]]) -> Dict[str, Any]:
    """Build a summary stats dict for generated molecule properties."""
    d: Dict[str, Any] = {
        "generated_mw_mean": smean(props["mw"]),
        "generated_mw_std": sstd(props["mw"]),
        "generated_logp_mean": smean(props["logp"]),
        "generated_logp_std": sstd(props["logp"]),
        "generated_qed_mean": smean(props["qed"]),
        "generated_qed_std": sstd(props["qed"]),
        "generated_lipinski_violations": smean(props["lipinski_violations"]) * 100,
    }
    if "sascore" in props:
        d["generated_sascore_mean"] = smean(props["sascore"])
        d["generated_sascore_std"] = sstd(props["sascore"])
    return d


def dataset_stats(properties: Dict[str, List[Any]], prefix: str) -> Dict[str, Any]:
    """Build summary stats for a reference dataset, keyed by *prefix*."""
    p = prefix.lower()
    d: Dict[str, Any] = {
        f"{p}_mw_mean": smean(properties["mw"]),
        f"{p}_mw_std": sstd(properties["mw"]),
        f"{p}_logp_mean": smean(properties["logp"]),
        f"{p}_logp_std": sstd(properties["logp"]),
        f"{p}_qed_mean": smean(properties["qed"]),
        f"{p}_qed_std": sstd(properties["qed"]),
        f"{p}_lipinski_violations": smean(properties["lipinski_violations"]) * 100,
    }
    if properties.get("sascore"):
        d[f"{p}_sascore_mean"] = smean(properties["sascore"])
        d[f"{p}_sascore_std"] = sstd(properties["sascore"])
    return d
