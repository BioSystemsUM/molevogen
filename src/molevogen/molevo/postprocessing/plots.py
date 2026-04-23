"""
molevogen.molevo.postprocessing.plots

Reusable plotting functions for EA evolution analysis and molecular postprocessing.
All functions return matplotlib Figure objects and optionally save to disk.

Usage:
    from molevogen.molevo.postprocessing import plots
    fig = plots.plot_objective_convergence(stats, objective_names)
"""

import os
from typing import Any, cast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors, QED as QED_module, Draw, DataStructs, rdFingerprintGenerator

_Descriptors = cast(Any, Descriptors)


# ── Style ─────────────────────────────────────────────────────────────────


def _apply_style():
    """Consistent plot styling."""
    plt.rcParams.update(
        {
            "figure.figsize": (12, 7),
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def _save_fig(fig, save_path, name):
    """Save figure if save_path is provided."""
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(os.path.join(save_path, name), bbox_inches="tight")


# ── A. Evolution Analysis (from stats/evolution pkl) ──────────────────────


def plot_objective_convergence(stats_list, objective_names=None, save_path=None):
    """Plot mean/best/worst per objective across generations.

    Parameters
    ----------
    stats_list : list[dict]
        Per-generation statistics as saved in __stats.pkl.
        Each entry is {obj_0: {best, worst, mean, median, std}, obj_1: ...}.
    objective_names : list[str] or None
        Human-readable names for each objective.
    """
    _apply_style()
    if not stats_list:
        return None

    n_obj = len(stats_list[0])
    obj_keys = sorted(stats_list[0].keys())
    if objective_names is None:
        objective_names = obj_keys

    generations = list(range(1, len(stats_list) + 1))

    n_cols = min(n_obj, 3)
    n_rows = int(np.ceil(n_obj / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

    for idx, key in enumerate(obj_keys):
        ax = axes[idx // n_cols, idx % n_cols]
        bests = [s[key]["best"] for s in stats_list]
        means = [s[key]["mean"] for s in stats_list]
        worsts = [s[key]["worst"] for s in stats_list]
        stds = [s[key]["std"] for s in stats_list]

        ax.plot(generations, bests, "o-", label="Best", linewidth=2, markersize=4)
        ax.plot(generations, means, "s-", label="Mean", linewidth=1.5, markersize=3)
        ax.fill_between(
            generations,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.2,
            label="±1 std",
        )
        ax.plot(generations, worsts, "v--", label="Worst", linewidth=1, markersize=3, alpha=0.6)

        name = objective_names[idx] if idx < len(objective_names) else key
        ax.set_title(name)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Remove unused subplots
    for idx in range(n_obj, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].set_visible(False)

    fig.suptitle("Objective Convergence Over Generations", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, save_path, "objective_convergence.png")
    return fig


def plot_population_dynamics(evolution_data, save_path=None):
    """Plot population size and deviations from target across generations.

    Parameters
    ----------
    evolution_data : dict
        Loaded from __evolution_data.pkl.
    """
    _apply_style()
    timeline = evolution_data.get("timeline", [])
    if not timeline:
        return None

    generations = [e["generation"] for e in timeline]
    pop_sizes = [e["population_size"] for e in timeline]
    expected = timeline[0].get("expected_size", pop_sizes[0])
    deviations = [e.get("size_deviation", p - expected) for e, p in zip(timeline, pop_sizes)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), height_ratios=[2, 1])

    ax1.plot(generations, pop_sizes, "o-", linewidth=2, markersize=5, label="Actual")
    ax1.axhline(y=expected, color="r", linestyle="--", alpha=0.7, label=f"Target ({expected})")
    ax1.set_ylabel("Population Size")
    ax1.set_title("Population Size Across Generations", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    colors = ["#2ecc71" if d == 0 else "#f39c12" if abs(d) <= 5 else "#e74c3c" for d in deviations]
    ax2.bar(generations, deviations, color=colors, alpha=0.8)
    ax2.axhline(y=0, color="k", linewidth=0.5)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Deviation")
    ax2.set_title("Population Size Deviation from Target", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, save_path, "population_dynamics.png")
    return fig


def plot_hypervolume_evolution(
    stats_list, reference_point=None, objective_names=None, save_path=None
):
    """Compute and plot hypervolume indicator over generations.

    Parameters
    ----------
    stats_list : list[dict]
        Per-generation statistics (from __stats.pkl).
    reference_point : list[float] or None
        Reference point for HV computation. If None, uses 1.1 × worst observed per objective.
    """
    _apply_style()
    if not stats_list:
        return None

    try:
        from jmetal.core.quality_indicator import HyperVolume
    except ImportError:
        print("jmetal not available — skipping hypervolume plot")
        return None

    obj_keys = sorted(stats_list[0].keys())

    # Build per-generation "best" front approximation from stats
    # Each generation contributes one point = [best_obj0, best_obj1, ...]
    # This is a rough approximation — true HV needs the full Pareto front
    hvs = []
    generations = []

    # Estimate reference point from worst values across all generations
    if reference_point is None:
        reference_point = []
        for key in obj_keys:
            worst_across = max(s[key]["worst"] for s in stats_list)
            reference_point.append(worst_across * 1.1)

    hv_calculator = HyperVolume(reference_point)

    for gen_idx, stats in enumerate(stats_list):
        # Build a synthetic front from best/mean points
        best_point = [stats[key]["best"] for key in obj_keys]
        mean_point = [stats[key]["mean"] for key in obj_keys]
        front = [best_point, mean_point]

        try:
            hv = hv_calculator.compute(front)
            hvs.append(hv)
            generations.append(gen_idx + 1)
        except Exception:
            continue

    if not hvs:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(generations, hvs, "o-", linewidth=2, markersize=5, color="#8e44ad")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Hypervolume")
    ax.set_title("Hypervolume Indicator Over Generations", fontweight="bold")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, save_path, "hypervolume_evolution.png")
    return fig


def plot_pareto_evolution(evolution_data, save_path=None):
    """Plot Pareto front size and ratio over generations.

    Parameters
    ----------
    evolution_data : dict
        Loaded from __evolution_data.pkl. Uses 'pareto_front_history' and/or
        'generation_metadata' keys.
    """
    _apply_style()
    pareto_history = evolution_data.get("pareto_front_history", [])
    gen_metadata = evolution_data.get("generation_metadata", [])

    records = []
    for entry in pareto_history:
        if "error" not in entry:
            records.append(
                {
                    "generation": entry["generation"],
                    "pareto_front_size": entry["pareto_front_size"],
                    "total_population": entry["total_population"],
                    "pareto_ratio": entry["pareto_front_size"] / entry["total_population"],
                }
            )
    for entry in gen_metadata:
        if "pareto_front_size" in entry:
            records.append(
                {
                    "generation": entry.get("generation", 0),
                    "pareto_front_size": entry["pareto_front_size"],
                    "pareto_ratio": entry.get("pareto_front_ratio", 0),
                }
            )

    if not records:
        return None

    df_pf = pd.DataFrame(records).drop_duplicates(subset=["generation"]).sort_values("generation")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(
        df_pf["generation"],
        df_pf["pareto_front_size"],
        "o-",
        color="#2980b9",
        linewidth=2,
        markersize=6,
    )
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Pareto Front Size")
    ax1.set_title("Pareto Front Size Evolution", fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        df_pf["generation"],
        df_pf["pareto_ratio"] * 100,
        "o-",
        color="#27ae60",
        linewidth=2,
        markersize=6,
    )
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Pareto Ratio (%)")
    ax2.set_title("Pareto Front as % of Population", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Pareto Front Evolution", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, save_path, "pareto_evolution.png")
    return fig


def plot_diversity_evolution(evolution_data, save_path=None):
    """Plot chemical and scaffold diversity over generations.

    Parameters
    ----------
    evolution_data : dict
        Loaded from __evolution_data.pkl. Uses 'generation_metadata' key.
    """
    _apply_style()
    gen_metadata = evolution_data.get("generation_metadata", [])

    records = []
    for entry in gen_metadata:
        if "population_chemical_diversity" in entry:
            records.append(
                {
                    "generation": entry.get("generation", 0),
                    "chemical_diversity": entry.get("population_chemical_diversity", np.nan),
                    "scaffold_diversity": entry.get("scaffold_diversity", np.nan),
                    "molecular_uniqueness": entry.get("molecular_uniqueness", np.nan),
                    "unique_molecules": entry.get("unique_molecules", np.nan),
                }
            )

    if not records:
        return None

    df_div = pd.DataFrame(records)
    n_panels = (
        int(df_div["chemical_diversity"].notna().any())
        + int(df_div["scaffold_diversity"].notna().any())
        + int(df_div["molecular_uniqueness"].notna().any())
    )
    if n_panels == 0:
        return None

    fig, axes = plt.subplots(
        1, max(n_panels, 1), figsize=(5.5 * max(n_panels, 1), 5), squeeze=False
    )
    ax_idx = 0

    if df_div["chemical_diversity"].notna().any():
        ax = axes[0, ax_idx]
        ax_idx += 1
        valid = df_div.dropna(subset=["chemical_diversity"])
        ax.plot(
            valid["generation"],
            valid["chemical_diversity"],
            "o-",
            color="#8e44ad",
            linewidth=2,
            markersize=5,
        )
        ax.set_xlabel("Generation")
        ax.set_ylabel("Chemical Diversity")
        ax.set_title("Tanimoto-based Diversity", fontweight="bold")
        ax.grid(True, alpha=0.3)

    if df_div["scaffold_diversity"].notna().any():
        ax = axes[0, ax_idx]
        ax_idx += 1
        valid = df_div.dropna(subset=["scaffold_diversity"])
        ax.plot(
            valid["generation"],
            valid["scaffold_diversity"],
            "o-",
            color="#e67e22",
            linewidth=2,
            markersize=5,
        )
        ax.set_xlabel("Generation")
        ax.set_ylabel("Scaffold Diversity")
        ax.set_title("Scaffold-based Diversity", fontweight="bold")
        ax.grid(True, alpha=0.3)

    if df_div["molecular_uniqueness"].notna().any():
        ax = axes[0, ax_idx]
        ax_idx += 1
        valid = df_div.dropna(subset=["molecular_uniqueness"])
        ax.plot(
            valid["generation"],
            valid["molecular_uniqueness"] * 100,
            "o-",
            color="#27ae60",
            linewidth=2,
            markersize=5,
        )
        ax.set_xlabel("Generation")
        ax.set_ylabel("Uniqueness (%)")
        ax.set_title("Molecular Uniqueness", fontweight="bold")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Molecular Diversity Over Generations", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, save_path, "diversity_evolution.png")
    return fig


def plot_failure_analysis(evolution_data, save_path=None):
    """Plot evaluation failure rates per generation.

    Parameters
    ----------
    evolution_data : dict
        Loaded from __evolution_data.pkl. Uses 'generation_metadata' key
        (entries with 'evaluation_failures' and 'failure_rate').
    """
    _apply_style()
    gen_metadata = evolution_data.get("generation_metadata", [])

    records = []
    for entry in gen_metadata:
        if "evaluation_failures" in entry:
            gen = entry.get("generation", 0)
            fail_counts = entry["evaluation_failures"]
            fail_rates = entry.get("failure_rate", [])
            for i, count in enumerate(fail_counts):
                rate = fail_rates[i] * 100 if i < len(fail_rates) else 0
                records.append(
                    {
                        "generation": gen,
                        "objective": f"Objective {i}",
                        "failure_count": count,
                        "failure_rate": rate,
                    }
                )

    if not records:
        return None

    df_fail = pd.DataFrame(records)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    pivot_counts = df_fail.pivot(
        index="generation", columns="objective", values="failure_count"
    ).fillna(0)
    pivot_counts.plot(kind="bar", ax=ax1, width=0.8)
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Failure Count")
    ax1.set_title("Evaluation Failures by Generation", fontweight="bold")
    ax1.legend(title="Objective", fontsize=8)
    ax1.grid(True, alpha=0.3)

    pivot_rates = df_fail.pivot(
        index="generation", columns="objective", values="failure_rate"
    ).fillna(0)
    pivot_rates.plot(kind="line", marker="o", ax=ax2, linewidth=2, markersize=5)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Failure Rate (%)")
    ax2.set_title("Evaluation Failure Rates", fontweight="bold")
    ax2.legend(title="Objective", fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Evaluation Failure Analysis", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, save_path, "failure_analysis.png")
    return fig


def plot_pareto_front(df, objective_cols, smiles_col="SMILES", save_path=None):
    """Plot Pareto front: pairwise scatter for 2-3 objectives, parallel coordinates for >3.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain objective_cols columns.
    objective_cols : list[str]
        Column names for each objective.
    """
    _apply_style()
    n_obj = len(objective_cols)

    if n_obj == 2:
        fig, ax = plt.subplots(figsize=(9, 7))
        scatter = ax.scatter(
            df[objective_cols[0]],
            df[objective_cols[1]],
            c=range(len(df)),
            cmap="viridis",
            alpha=0.6,
            s=30,
            edgecolors="k",
            linewidths=0.3,
        )
        ax.set_xlabel(objective_cols[0])
        ax.set_ylabel(objective_cols[1])
        ax.set_title("Pareto Front Approximation", fontweight="bold")
        plt.colorbar(scatter, ax=ax, label="Solution index")
        ax.grid(True, alpha=0.3)

    elif n_obj == 3:
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")
        scatter = ax.scatter(
            df[objective_cols[0]],
            df[objective_cols[1]],
            df[objective_cols[2]],
            c=range(len(df)),
            cmap="viridis",
            alpha=0.6,
            s=30,
        )
        ax.set_xlabel(objective_cols[0])
        ax.set_ylabel(objective_cols[1])
        ax.set_zlabel(objective_cols[2])
        ax.set_title("Pareto Front Approximation (3D)", fontweight="bold")
        plt.colorbar(scatter, ax=ax, label="Solution index", shrink=0.6)

    else:
        # Parallel coordinates for >3 objectives
        fig, ax = plt.subplots(figsize=(12, 6))
        df_norm = df[objective_cols].copy()
        for col in objective_cols:
            r = df_norm[col].max() - df_norm[col].min()
            if r > 0:
                df_norm[col] = (df_norm[col] - df_norm[col].min()) / r

        for i in range(len(df_norm)):
            ax.plot(
                range(n_obj), df_norm.iloc[i].values, alpha=0.15, color="steelblue", linewidth=0.8
            )

        # Highlight top 5% by first objective
        top_n = max(1, len(df_norm) // 20)
        top_idx = df[objective_cols[0]].nlargest(top_n).index
        for i in top_idx:
            if i in df_norm.index:
                ax.plot(
                    range(n_obj), df_norm.loc[i].values, alpha=0.7, color="#e74c3c", linewidth=1.5
                )

        ax.set_xticks(range(n_obj))
        ax.set_xticklabels(objective_cols, rotation=15)
        ax.set_ylabel("Normalized Score")
        ax.set_title("Parallel Coordinates — Final Population (red = top 5%)", fontweight="bold")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, save_path, "pareto_front.png")
    return fig


def plot_pairwise_objectives(df, objective_cols, save_path=None):
    """Scatter matrix of all objective pairs, colored by composite score if available."""
    _apply_style()
    if len(objective_cols) < 2:
        return None

    plot_cols = objective_cols[:]
    if "composite_score" in df.columns:
        plot_cols.append("composite_score")

    g = sns.pairplot(
        df[plot_cols].dropna(), corner=True, plot_kws={"alpha": 0.3, "s": 12, "edgecolor": "none"}
    )
    g.fig.suptitle("Objective Score Relationships", y=1.02, fontweight="bold")
    _save_fig(g.fig, save_path, "objective_pairplot.png")
    return g.fig


def plot_validity_per_generation(
    df_complete, smiles_col="SMILES", gen_col="Generation", save_path=None
):
    """Plot SMILES validity rate per generation from the COMPLETE population CSV."""
    _apply_style()
    if gen_col not in df_complete.columns or smiles_col not in df_complete.columns:
        return None

    df = df_complete.copy()
    df["_valid"] = df[smiles_col].apply(
        lambda s: 1 if Chem.MolFromSmiles(str(s)) is not None else 0
    )

    gen_stats = (
        df.groupby(gen_col).agg(total=("_valid", "count"), valid=("_valid", "sum")).reset_index()
    )
    gen_stats["validity_rate"] = gen_stats["valid"] / gen_stats["total"] * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        gen_stats[gen_col],
        gen_stats["validity_rate"],
        "o-",
        linewidth=2,
        markersize=5,
        color="#27ae60",
    )
    ax.axhline(
        y=gen_stats["validity_rate"].mean(),
        color="gray",
        linestyle="--",
        alpha=0.5,
        label=f"Mean: {gen_stats['validity_rate'].mean():.1f}%",
    )
    ax.set_xlabel("Generation")
    ax.set_ylabel("Valid SMILES (%)")
    ax.set_title("SMILES Validity Rate Per Generation", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, save_path, "validity_per_generation.png")
    return fig


# ── B. Molecular Analysis (from CSV data) ────────────────────────────────


def compute_molecular_properties(df, smiles_col="SMILES"):
    """Add RDKit molecular property columns to a DataFrame.

    Returns the modified DataFrame with columns:
    MW, logP, TPSA, QED, HBD, HBA, NumRotatableBonds, NumAromaticRings, HeavyAtomCount
    """
    props = []
    for smi in df[smiles_col]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            props.append(
                {
                    "MW": _Descriptors.MolWt(mol),
                    "logP": _Descriptors.MolLogP(mol),
                    "TPSA": _Descriptors.TPSA(mol),
                    "QED": QED_module.qed(mol),
                    "HBD": _Descriptors.NumHDonors(mol),
                    "HBA": _Descriptors.NumHAcceptors(mol),
                    "RotBonds": _Descriptors.NumRotatableBonds(mol),
                    "AromaticRings": _Descriptors.NumAromaticRings(mol),
                    "HeavyAtoms": _Descriptors.HeavyAtomCount(mol),
                }
            )
        else:
            props.append(
                {
                    k: np.nan
                    for k in [
                        "MW",
                        "logP",
                        "TPSA",
                        "QED",
                        "HBD",
                        "HBA",
                        "RotBonds",
                        "AromaticRings",
                        "HeavyAtoms",
                    ]
                }
            )
    props_df = pd.DataFrame(props)
    for col in props_df.columns:
        df[col] = props_df[col].values
    return df


def plot_score_distributions(df, objective_cols, save_path=None):
    """Violin + box plots for each objective score."""
    _apply_style()
    n = len(objective_cols)
    if n == 0:
        return None

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), squeeze=False)
    for i, col in enumerate(objective_cols):
        ax = axes[0, i]
        data = df[col].dropna()
        parts = ax.violinplot(data, showmeans=True, showmedians=True)
        for pc in parts["bodies"]:
            pc.set_facecolor("steelblue")
            pc.set_alpha(0.6)
        ax.set_title(col)
        ax.set_ylabel("Score")
        ax.set_xticks([])
        ax.grid(True, alpha=0.3)
        # Annotate
        ax.text(
            0.95,
            0.95,
            f"mean={data.mean():.3f}\nmed={data.median():.3f}\nstd={data.std():.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    fig.suptitle("Objective Score Distributions (Final Population)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, save_path, "score_distributions.png")
    return fig


def plot_molecular_property_distributions(df, save_path=None):
    """Box + strip plots for core molecular properties with drug-like reference ranges."""
    _apply_style()
    prop_cols = ["MW", "logP", "TPSA", "QED"]
    available = [c for c in prop_cols if c in df.columns]
    if not available:
        return None

    # Lipinski / drug-like reference ranges
    ref_ranges = {
        "MW": (150, 500),
        "logP": (-0.4, 5.0),
        "TPSA": (20, 140),
        "QED": (0.3, 1.0),
    }

    fig, axes = plt.subplots(1, len(available), figsize=(4.5 * len(available), 5), squeeze=False)
    for i, col in enumerate(available):
        ax = axes[0, i]
        data = df[col].dropna()
        ax.boxplot(
            data, widths=0.4, patch_artist=True, boxprops=dict(facecolor="lightblue", alpha=0.7)
        )
        ax.scatter(
            np.ones(len(data)) + np.random.normal(0, 0.02, len(data)),
            data,
            alpha=0.15,
            s=8,
            color="steelblue",
        )

        if col in ref_ranges:
            lo, hi = ref_ranges[col]
            ax.axhspan(lo, hi, alpha=0.1, color="green", label="Drug-like range")

        ax.set_title(col)
        ax.set_xticks([])
        ax.grid(True, alpha=0.3)

        # Stats annotation
        pct_in_range = 0
        if col in ref_ranges:
            lo, hi = ref_ranges[col]
            pct_in_range = ((data >= lo) & (data <= hi)).mean() * 100
            ax.text(
                0.95,
                0.02,
                f"{pct_in_range:.0f}% in range",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
            )

    fig.suptitle(
        "Molecular Property Distributions vs Drug-like Ranges (green)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, save_path, "molecular_properties.png")
    return fig


def plot_scores_per_generation(df_complete, objective_cols, gen_col="Generation", save_path=None):
    """Box plots of objective scores per generation (from COMPLETE CSV)."""
    _apply_style()
    if gen_col not in df_complete.columns:
        return None

    available = [c for c in objective_cols if c in df_complete.columns]
    if not available:
        return None

    n = len(available)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.5 * n), squeeze=False)

    for i, col in enumerate(available):
        ax = axes[i, 0]
        gens = sorted(df_complete[gen_col].unique())
        data_per_gen = [df_complete[df_complete[gen_col] == g][col].dropna().values for g in gens]

        bp = ax.boxplot(
            data_per_gen, labels=[str(int(g)) for g in gens], patch_artist=True, widths=0.6
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.7)

        ax.set_xlabel("Generation")
        ax.set_ylabel(col)
        ax.set_title(f"{col} Distribution Per Generation")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Score Evolution Across Generations", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, save_path, "scores_per_generation.png")
    return fig


def plot_top_molecules_grid(df, smiles_col="SMILES", score_col=None, n=10, save_path=None):
    """Draw 2D structure grid of top-N molecules.

    Parameters
    ----------
    df : pd.DataFrame
        Should be pre-sorted or will be sorted by score_col descending.
    score_col : str or None
        Column to rank by (higher = better). If None, uses first n rows.
    n : int
        Number of molecules to show.
    """
    if score_col and score_col in df.columns:
        top = df.nlargest(n, score_col)
    else:
        top = df.head(n)

    mols = []
    legends = []
    for _, row in top.iterrows():
        mol = Chem.MolFromSmiles(str(row[smiles_col]))
        if mol:
            mols.append(mol)
            if score_col and score_col in row.index:
                legends.append(f"{score_col}={row[score_col]:.3f}")
            else:
                legends.append("")

    if not mols:
        return None

    img = Draw.MolsToGridImage(
        mols, molsPerRow=min(len(mols), 4), subImgSize=(350, 250), legends=legends
    )
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        out_path = os.path.join(save_path, "top_molecules.png")
        # MolsToGridImage may return PIL Image or IPython Image depending on context
        if hasattr(img, "save"):
            img.save(out_path)
        elif hasattr(img, "data"):
            with open(out_path, "wb") as f:
                f.write(img.data)
    return img


def select_diverse_top_n(
    df, smiles_col="SMILES", score_col="composite_score", threshold=None, n=10
):
    """Select top-N diverse molecules using greedy MaxMin Tanimoto.

    Parameters
    ----------
    df : pd.DataFrame
    threshold : float or None
        Minimum score to consider. If None, use all molecules.
    n : int
        Number of diverse molecules to select.

    Returns
    -------
    pd.DataFrame — subset of df with the selected diverse molecules.
    """
    pool = df.copy()
    if threshold is not None and score_col in pool.columns:
        pool = pool[pool[score_col] >= threshold]
    if score_col in pool.columns:
        pool = pool.sort_values(score_col, ascending=False)
    pool = pool.reset_index(drop=True)

    if len(pool) == 0:
        return pd.DataFrame()

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    valid_idx = []
    for idx, smi in enumerate(pool[smiles_col]):
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            fps.append(gen.GetFingerprint(mol))
            valid_idx.append(idx)
    pool = pool.iloc[valid_idx].reset_index(drop=True)

    if len(pool) == 0 or len(fps) == 0:
        return pd.DataFrame()

    # Greedy MaxMin
    selected = [0]
    while len(selected) < min(n, len(fps)):
        min_sims = []
        for i in range(len(fps)):
            if i in selected:
                min_sims.append(-1)
                continue
            sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in selected]
            min_sims.append(max(sims))
        best = min(range(len(min_sims)), key=lambda i: min_sims[i] if min_sims[i] >= 0 else 999)
        selected.append(best)

    return pool.iloc[selected].reset_index(drop=True)


# ── C. Summary Statistics ─────────────────────────────────────────────────


def generate_summary_text(
    df_final, df_complete, objective_cols, evolution_data=None, stats_list=None, smiles_col="SMILES"
):
    """Generate a text summary of the EA run for printing / report header.

    Returns a multi-line string.
    """
    lines = []
    lines.append("=" * 65)
    lines.append("EA OPTIMIZATION SUMMARY")
    lines.append("=" * 65)

    # Config
    if evolution_data:
        cfg = evolution_data.get("config_snapshot", {})
        lines.append(f"Algorithm: {cfg.get('algorithm', '?')}")
        lines.append(f"Model: {cfg.get('model', '?')}")
        lines.append(f"Population size: {cfg.get('population_size', '?')}")
        lines.append(f"Generations: {cfg.get('generations', '?')}")

    # Final population
    if df_final is not None and len(df_final) > 0:
        lines.append(f"\nFinal population: {len(df_final)} molecules")
        valid = df_final[smiles_col].apply(lambda s: Chem.MolFromSmiles(str(s)) is not None).sum()
        lines.append(f"Valid SMILES: {valid}/{len(df_final)} ({valid / len(df_final) * 100:.1f}%)")
        unique = df_final[smiles_col].nunique()
        lines.append(
            f"Unique SMILES: {unique}/{len(df_final)} ({unique / len(df_final) * 100:.1f}%)"
        )

    # Objective performance
    if df_final is not None and objective_cols:
        lines.append("\nObjective Performance (final population):")
        for col in objective_cols:
            if col in df_final.columns:
                data = df_final[col].dropna()
                lines.append(
                    f"  {col}: best={data.max():.4f}  mean={data.mean():.4f} ± {data.std():.4f}"
                )

    # Complete population
    if df_complete is not None and len(df_complete) > 0:
        lines.append(f"\nTotal evaluated molecules: {len(df_complete)}")

    lines.append("=" * 65)
    return "\n".join(lines)
