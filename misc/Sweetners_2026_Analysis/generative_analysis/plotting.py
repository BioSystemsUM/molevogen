"""
Figures for the sweet26 generative analysis.

Reading the evolution pkl
-------------------------
jMetal minimises internally, so a maximised objective is stored negated, and
`evolution_table` negates it back: every column it returns is in the same
"higher is better" units as the result CSVs.

Two things about those columns, both checked against the COMPLETE csvs of the
30-Oct runs rather than assumed:

**Generation numbering.** The pkl counts generations from 1 and the csv from
0, over the same hundred generations: pkl generation *g* is csv generation
*g - 1*. `SweetMetrics.per_generation` renumbers the csv side to match, so
`merge_trajectories` is a plain join.

**`best_*` is cumulative, not per-generation.** `objectives_min[j]` negated is
the best value seen *up to and including* that generation, not the best in it:
it equals `cummax` of the csv's per-generation maximum, exactly, for both
objectives. So `best_probSweet` is monotone non-decreasing by construction and
a flat stretch means "no improvement", not "no variation" -- it cannot show a
population losing ground. Use the csv-derived `best_sweet` from
`SweetMetrics.per_generation` for the best *in* a generation.

`objectives_mean` and `objectives_std` reconstruct from neither the
per-generation nor the cumulative csv statistics, so what population they
average over is not established here. Prefer the csv-derived `mean_sweet` and
`std_sweet`, whose denominator is stated.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import style as st
from metrics import HV_REFERENCE, SWEET, QUALITY, hypervolume_2d

OBJECTIVES = (SWEET, QUALITY)


# ------------------------------------------------------------------ tables

def evolution_table(runs, hv_reference=HV_REFERENCE):
    """
    Per-generation trajectory for every repeat of every configuration.

    Columns: Config, run, generation, best_/mean_ per objective,
    pareto_size and the hypervolume of that generation's Pareto front over a
    shared reference point.
    """
    rows = []
    for name, run in runs.items():
        for ts, data in run.iter_evolution():
            fronts = {f["generation"]: f for f in data.get("pareto_front_history", [])}
            for item in data.get("generation_metadata", []):
                gen = int(item["generation"])
                row = {"Config": name, "run": ts, "generation": gen,
                       "pareto_size": item.get("pareto_front_size")}
                for j, obj in enumerate(OBJECTIVES):
                    row[f"best_{obj}"] = -float(item["objectives_min"][j])
                    row[f"mean_{obj}"] = -float(item["objectives_mean"][j])
                    row[f"std_{obj}"] = float(item["objectives_std"][j])

                front = fronts.get(gen)
                if front:
                    pts = np.array([[-o for o in m["objectives"]]
                                    for m in front.get("pareto_molecules", [])])
                    row["hypervolume"] = hypervolume_2d(pts, hv_reference) if pts.size else np.nan
                else:
                    row["hypervolume"] = np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def merge_trajectories(gen_df, evo_df):
    """
    The full per-generation trajectory: population metrics from the COMPLETE
    csvs, Pareto-front metrics from the evolution pkls.

    Both sides are on the pkl's 1-based generation numbering
    (`SweetMetrics.per_generation` applies the offset), so this is a plain
    join on (Config, run, generation). `pareto_size` is renamed
    `nondominated_size`, which is what it is.

    A left join: a repeat whose pkl is missing keeps its population metrics
    with the front columns empty, rather than dropping out of the table.
    """
    keys = ["Config", "run", "generation"]
    front = evo_df.rename(columns={"pareto_size": "nondominated_size"})
    front_columns = [c for c in ("nondominated_size", "hypervolume")
                     if c in front.columns]
    merged = gen_df.merge(front[keys + front_columns], on=keys, how="left")

    missing = merged["nondominated_size"].isna().sum() if front_columns else len(merged)
    if missing:
        print(f"[WARN] {missing} of {len(merged)} generations have no Pareto-front "
              f"row; check that every repeat has its __evolution_data.pkl")
    return merged


def final_pareto_fronts(runs, hv_reference=HV_REFERENCE):
    """The last generation's Pareto molecules per configuration and repeat."""
    rows = []
    for name, run in runs.items():
        for ts, data in run.iter_evolution():
            history = data.get("pareto_front_history", [])
            if not history:
                continue
            last = max(history, key=lambda f: f["generation"])
            for mol in last.get("pareto_molecules", []):
                sweet, quality = (-o for o in mol["objectives"])
                rows.append({"Config": name, "run": ts,
                             "generation": last["generation"],
                             SWEET: sweet, QUALITY: quality})
    return pd.DataFrame(rows)


def _band(df, column, by="generation"):
    """Mean and std of `column` per generation, across repeats."""
    g = df.groupby(by)[column].agg(["mean", "std", "count"]).reset_index()
    g["std"] = g["std"].fillna(0.0)
    return g


# ----------------------------------------------------------------- figures

def plot_convergence(evo_df, column, ax=None, configs=None, title=None,
                     ylabel=None, band=True, direct_labels=True,
                     figsize=(5.2, 3.2), ylim=None):
    """
    One trajectory per configuration: mean across repeats, +/- 1 std as a band.

    Identity is carried by colour *and* line style, plus a direct label at the
    right end of each line and a legend.
    """
    configs = configs or [c for c in st.CONFIG_ORDER if c in set(evo_df["Config"])]
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    for config in configs:
        sub = evo_df[evo_df["Config"] == config]
        if sub.empty:
            continue
        g = _band(sub, column)
        s = st.style(config)
        if band:
            ax.fill_between(g["generation"], g["mean"] - g["std"], g["mean"] + g["std"],
                            color=s["color"], alpha=0.14, linewidth=0)
        ax.plot(g["generation"], g["mean"], **s)
        if direct_labels:
            st.label_line_end(ax, g["generation"].iloc[-1], g["mean"].iloc[-1],
                              st.LABEL[config], config)

    ax.set_xlabel("Generation")
    ax.set_ylabel(ylabel or st.metric_label(column))
    if title:
        ax.set_title(title, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    st.legend(ax)
    return ax


def plot_convergence_grid(evo_df, columns=None, figsize=(10.5, 3.4), suptitle=None):
    """A convergence panel per objective, side by side on their own axes.

    Two measures of different scale never share a y axis; each gets its own
    panel instead.
    """
    columns = columns or [f"best_{SWEET}", f"best_{QUALITY}"]
    fig, axes = plt.subplots(1, len(columns), figsize=figsize)
    axes = np.atleast_1d(axes)
    for ax, column in zip(axes, columns):
        kind, obj = column.split("_", 1)
        plot_convergence(evo_df, column, ax=ax,
                         title=f"{'Best' if kind == 'best' else 'Population mean'} {obj}",
                         ylabel=st.OBJECTIVE_LABEL.get(obj, obj),
                         direct_labels=False)
    for ax in axes[1:]:
        leg = ax.get_legend()
        if leg:
            leg.remove()
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, weight="semibold")
    fig.tight_layout()
    return fig, axes


def plot_trajectory_grid(evo_df, columns, ncols=2, panel_size=(5.0, 3.1),
                         titles=None, suptitle=None, ylims=None,
                         direct_labels=False):
    """
    A convergence panel per column, on a grid, each with its own y axis.

    For the population-metric and Pareto-front panels of the per-generation
    trajectory. Each metric keeps its own axis: validity sits near 1.0 and
    hypervolume near 4, and forcing them onto a shared scale would flatten
    whichever is smaller into a flat line.

    `columns` may name any column of the merged trajectory. One legend, on the
    first panel, because the four series are the same everywhere.
    """
    columns = [c for c in columns if c in evo_df.columns]
    if not columns:
        raise ValueError("none of the requested columns are in the trajectory")

    ncols = min(ncols, len(columns))
    nrows = -(-len(columns) // ncols)
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    flat = axes.ravel()

    titles = titles or {}
    ylims = ylims or {}
    for ax, column in zip(flat, columns):
        plot_convergence(evo_df, column, ax=ax,
                         title=titles.get(column, st.metric_title(column)),
                         ylabel=st.metric_label(column),
                         ylim=ylims.get(column),
                         direct_labels=direct_labels)
    for ax in flat[1:]:
        leg = ax.get_legend()
        if leg:
            leg.remove()
    for ax in flat[len(columns):]:
        ax.set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, weight="semibold")
    fig.tight_layout()
    return fig, axes


#: The population health of a generation: how much of what the decoder emits
#: is a molecule at all, how much of it is new, how much clears the sweetness
#: bar, and how spread out it is.
POPULATION_COLUMNS = ("validity", "uniqueness", "frac_sweet", "internal_diversity")

#: The two-objective search front: how much objective space it dominates and
#: how many molecules hold it up.
FRONT_COLUMNS = ("hypervolume", "nondominated_size")


def plot_population_metrics(evo_df, columns=POPULATION_COLUMNS, **kwargs):
    """
    Validity, uniqueness, the sweet fraction and internal diversity.

    The placeholder `"frac_sweet"` resolves to whichever `frac_sweet_<NNN>`
    column the trajectory actually carries, so the panel follows the threshold
    the table was built with instead of needing the two kept in step by hand.
    """
    resolved = []
    for column in columns:
        if column == "frac_sweet":
            found = [c for c in evo_df.columns if st._FRAC_SWEET.match(c)]
            resolved.extend(sorted(found))
        else:
            resolved.append(column)
    return plot_trajectory_grid(evo_df, resolved, ncols=2, **kwargs)


def plot_front_metrics(evo_df, columns=FRONT_COLUMNS, **kwargs):
    """Hypervolume and non-dominated front size per generation."""
    return plot_trajectory_grid(evo_df, list(columns), ncols=2, **kwargs)


def plot_pareto_facets(front_df, configs=None, figsize=(8.4, 7.0),
                       context_color=st.NEUTRAL, suptitle=None, ylim=None,
                       legend_loc="lower left"):
    """
    Final Pareto fronts as 2x2 small multiples.

    One configuration per panel in its own colour, with every other
    configuration behind it in neutral grey for reference. Faceting here is
    deliberate: four overlapping scatter colours would be an all-pairs colour
    problem, and dense fronts overplot.
    """
    configs = configs or [c for c in st.CONFIG_ORDER if c in set(front_df["Config"])]
    ncols = 2
    nrows = int(np.ceil(len(configs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, config in zip(axes, configs):
        others = front_df[front_df["Config"] != config]
        ax.scatter(others[SWEET], others[QUALITY], s=10, color=context_color,
                   alpha=0.55, linewidth=0, label="other configurations")
        sub = front_df[front_df["Config"] == config]
        ax.scatter(sub[SWEET], sub[QUALITY], s=26, color=st.color(config),
                   edgecolor=st.SURFACE, linewidth=0.6, label=st.LABEL[config])
        ax.set_title(st.LABEL[config], loc="left", color=st.TEXT_PRIMARY)
        ax.set_xlabel(st.OBJECTIVE_LABEL[SWEET])
        ax.set_ylabel(st.OBJECTIVE_LABEL[QUALITY])
        if ylim:
            ax.set_ylim(*ylim)
        st.legend(ax, loc=legend_loc, markerscale=1.0)

    for ax in axes[len(configs):]:
        ax.set_visible(False)
    for ax in axes[:len(configs)]:
        ax.label_outer()
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, weight="semibold")
    fig.tight_layout()
    return fig, axes


def plot_distributions(runs, objective=SWEET, last_generations=1, configs=None,
                       figsize=(6.0, 3.4), bins=60, log=True):
    """
    Distribution of an objective over the final generation(s), per configuration.

    Step histograms rather than filled ones: four filled distributions on one
    axis would hide each other.
    """
    configs = configs or [c for c in st.CONFIG_ORDER if c in runs]
    fig, ax = plt.subplots(figsize=figsize)

    for config in configs:
        run = runs[config]
        values = []
        for _, df in run.iter_complete():
            cutoff = df["Generation"].max() - (last_generations - 1)
            values.append(df.loc[df["Generation"] >= cutoff, objective])
        if not values:
            continue
        v = pd.concat(values)
        s = st.style(config)
        ax.hist(v, bins=bins, histtype="step", linewidth=1.8,
                color=s["color"], linestyle=s["linestyle"], label=s["label"])

    if log:
        ax.set_yscale("log")
    ax.set_xlabel(st.OBJECTIVE_LABEL.get(objective, objective))
    ax.set_ylabel("Molecules" + (" (log scale)" if log else ""))
    gen_text = ("final generation" if last_generations == 1
                else f"final {last_generations} generations")
    ax.set_title(f"{objective} across the {gen_text}, all repeats pooled", loc="left")
    st.legend(ax)
    fig.tight_layout()
    return fig, ax


def plot_metric_bars(df_runs, metrics, configs=None, figsize=None, decimals=3):
    """
    Mean +/- std across repeats, one grouped panel per metric.

    Values are direct-labelled: three of the four series colours sit below 3:1
    contrast on a light surface, so the numbers must be legible without them.
    """
    configs = configs or [c for c in st.CONFIG_ORDER if c in set(df_runs["Config"])]
    metrics = list(metrics)
    figsize = figsize or (3.0 * len(metrics) + 0.8, 3.2)
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    axes = np.atleast_1d(axes)

    for ax, metric in zip(axes, metrics):
        g = df_runs.groupby("Config")[metric].agg(["mean", "std"]).reindex(configs)
        x = np.arange(len(configs))
        ax.bar(x, g["mean"], yerr=g["std"].fillna(0.0), width=0.68,
               color=[st.color(c) for c in configs],
               edgecolor=st.SURFACE, linewidth=2.0,  # 2px surface gap between bars
               error_kw={"ecolor": st.TEXT_MUTED, "elinewidth": 1.0, "capsize": 3})
        for xi, m in zip(x, g["mean"]):
            if pd.notna(m):
                ax.annotate(f"{m:.{decimals}f}", (xi, m), xytext=(0, 4),
                            textcoords="offset points", ha="center",
                            fontsize=8, color=st.TEXT_SECONDARY)
        ax.set_xticks(x)
        ax.set_xticklabels([st.LABEL[c].replace(" ", "\n") for c in configs])
        ax.set_title(metric, loc="left")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.16)

    fig.tight_layout()
    return fig, axes


def plot_top_molecules(df, n=6, score_columns=(SWEET, QUALITY), mols_per_row=3,
                       sub_img_size=(320, 260)):
    """
    Grid of the n best molecules, captioned with their scores.

    `df` must carry SMILES plus the score columns, already sorted the way the
    caller wants the molecules ranked.
    """
    from rdkit import Chem
    from rdkit.Chem import Draw

    top = df.head(n)
    mols, legends = [], []
    for _, row in top.iterrows():
        mol = Chem.MolFromSmiles(str(row["SMILES"]))
        if mol is None:
            continue
        mols.append(mol)
        parts = [f"{c} {row[c]:.3f}" for c in score_columns if c in row]
        if "Config" in row:
            parts.insert(0, st.LABEL.get(row["Config"], str(row["Config"])))
        legends.append("\n".join(parts))

    if not mols:
        print("[WARN] no drawable molecules.")
        return None
    return Draw.MolsToGridImage(mols, molsPerRow=mols_per_row, legends=legends,
                                subImgSize=sub_img_size)
