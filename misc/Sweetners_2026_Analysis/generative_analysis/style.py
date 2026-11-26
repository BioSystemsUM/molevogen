"""
Shared plotting style and configuration identity for the sweet26 analysis.

One place for the four configurations and their visual encoding, so every
figure in the notebook paints the same configuration the same way.

Colour carries the entity, never its rank: the mapping below is fixed and is
not re-assigned when a subset of configurations is plotted. Representation and
training regime are *also* encoded by line style (PRIOR dashed, TFL solid), so
identity never rests on colour alone.
"""

import re

import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots 1-4 of the validated default palette, in slot order.
SERIES = {
    "VAE_SMILES_PRIOR":  "#2a78d6",  # blue
    "VAE_SMILES_TFL":    "#eb6834",  # orange
    "VAE_SELFIES_PRIOR": "#1baf7a",  # aqua
    "VAE_SELFIES_TFL":   "#eda100",  # yellow
}

# Fixed plotting order: representation first, then regime.
CONFIG_ORDER = list(SERIES)

# Four distinct dash patterns, not two: the two TFL trajectories sit on top of
# each other for most of the run (both saturate probSweet by generation 1), and
# a shared line style would let one hide the other completely.
LINESTYLE = {
    "VAE_SMILES_PRIOR":  (0, (4, 2)),
    "VAE_SMILES_TFL":    "-",
    "VAE_SELFIES_PRIOR": (0, (1, 1.6)),
    "VAE_SELFIES_TFL":   (0, (6, 1.6, 1, 1.6)),
}

LABEL = {
    "VAE_SMILES_PRIOR":  "SMILES prior",
    "VAE_SMILES_TFL":    "SMILES TFL",
    "VAE_SELFIES_PRIOR": "SELFIES prior",
    "VAE_SELFIES_TFL":   "SELFIES TFL",
}

# Ink and surface tokens. Text wears text tokens, never the series colour.
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8982"
NEUTRAL = "#c3c2b7"

OBJECTIVE_LABEL = {
    "probSweet": "probSweet (sweetness probability)",
    "MolQuality": "MolQuality (aggregate)",
}

# Axis labels for the per-generation trajectory columns. The unit goes in the
# label rather than the title, so a panel read on its own still says what it
# is measuring and over what.
METRIC_LABEL = {
    "mean_sweet": "Mean probSweet",
    "best_sweet": "Best probSweet",
    "std_sweet": "Std of probSweet",
    # frac_sweet_<NNN> for any threshold is handled in `metric_label`.
    "composite_quality": "Mean MolQuality",
    "validity": "Fraction RDKit-parseable",
    "uniqueness": "Unique fraction of valid",
    "internal_diversity": "Mean pairwise Tanimoto distance",
    "hypervolume": "Hypervolume over (0, 0)",
    "nondominated_size": "Non-dominated front size",
    "n_valid": "Valid individuals",
    "novelty_guacamol": "Novelty vs GuacaMol",
    "novelty_sweet26": "Novelty vs sweet26 positives",
}


# Short panel titles. The y axis carries the full definition, so repeating it
# in the title only costs the panel its width.
METRIC_TITLE = {
    "mean_sweet": "Mean sweetness",
    "best_sweet": "Best sweetness",
    "std_sweet": "Sweetness spread",
    # frac_sweet_<NNN> for any threshold is handled in `metric_title`.
    "composite_quality": "Composite quality",
    "validity": "Validity",
    "uniqueness": "Uniqueness",
    "internal_diversity": "Internal diversity",
    "hypervolume": "Hypervolume",
    "nondominated_size": "Front size",
    "n_valid": "Valid individuals",
    "novelty_guacamol": "Novelty (GuacaMol)",
    "novelty_sweet26": "Novelty (sweet26)",
}


#: `frac_sweet_080`, `frac_sweet_090`, ... -- the threshold is in the name, so
#: the label is built from it rather than one entry per threshold.
_FRAC_SWEET = re.compile(r"^frac_sweet_(\d{2,3})$")


def _sweet_threshold(column):
    """The threshold a `frac_sweet_<NNN>` column counts at, or None."""
    m = _FRAC_SWEET.match(column)
    return int(m.group(1)) / 100 if m else None


def metric_title(column):
    """The short panel title for a trajectory column."""
    if column in METRIC_TITLE:
        return METRIC_TITLE[column]
    if _sweet_threshold(column) is not None:
        return "Sweet fraction"
    return metric_label(column)


def metric_label(column):
    """The axis label for a trajectory column, falling back to its name."""
    if column in METRIC_LABEL:
        return METRIC_LABEL[column]
    threshold = _sweet_threshold(column)
    if threshold is not None:
        return f"Fraction with probSweet $\\geq$ {threshold:.2f}"
    # best_probSweet / mean_MolQuality and friends.
    if "_" in column:
        kind, rest = column.split("_", 1)
        if rest in OBJECTIVE_LABEL:
            # "best" from the evolution pkl is the best seen so far, not the
            # best in the generation, so the axis has to say so -- the curve
            # is monotone by construction. See plotting.py's module docstring.
            prefix = {"best": "Best", "mean": "Mean", "std": "Std of"}.get(kind)
            if kind == "best":
                return f"Best {rest} so far (cumulative)"
            if prefix:
                return f"{prefix} {rest}"
    return column


def color(config):
    return SERIES[config]


def style(config):
    """Colour plus the secondary encoding, ready to splat into a plot call."""
    return {
        "color": SERIES[config],
        "linestyle": LINESTYLE[config],
        "label": LABEL[config],
    }


def use_style(fontsize=9):
    """Recessive grid and axes, thin marks, no top/right spines."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": fontsize,
        "axes.labelsize": fontsize,
        "axes.titlesize": fontsize + 1,
        "axes.titleweight": "semibold",
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "xtick.labelcolor": TEXT_SECONDARY,
        "ytick.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": NEUTRAL,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": NEUTRAL,
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.45,
        "axes.axisbelow": True,
        "lines.linewidth": 2.0,
        "lines.markersize": 4,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def legend(ax, **kwargs):
    """A legend is always present for two or more series."""
    opts = {"loc": "best", "handlelength": 2.4, "labelcolor": TEXT_SECONDARY}
    opts.update(kwargs)
    return ax.legend(**opts)


def label_line_end(ax, x, y, text, config, dx=1.5, fontsize=8):
    """Direct label at the right end of a trajectory (four series or fewer)."""
    ax.annotate(
        text, xy=(x, y), xytext=(x + dx, y),
        textcoords="data", va="center", ha="left",
        fontsize=fontsize, color=TEXT_SECONDARY,
        annotation_clip=False,
    )


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
