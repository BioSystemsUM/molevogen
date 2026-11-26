"""
Generative benchmark metrics for the sweet26 case study.

The sweet26 EA maximises two objectives, both written to the result CSVs with
jMetal's negation already undone, so higher is better for both:

    probSweet    P(sweet) from the DeepMol sweetness classifier, in [0, 1]
    MolQuality   aggregate of MW-in-range, large rings, chirality, logP and
                 non-toxicity (weights in caseStudies/sweet26.py)

This differs from the DRD3 benchmark, where the single objective was a docking
score and *lower* was better. Everything here is phrased as "higher is better".

Deduplication comes before the expensive steps: the EA re-evaluates the same
molecule many times across 100 generations (typically ~13k unique SMILES in
50k rows), and diversity, novelty and the structural-alert filter are all
properties of a molecule, not of an evaluation.
"""

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.*")

SWEET = "probSweet"
QUALITY = "MolQuality"
GENERATION = "Generation"

#: Sweetness a molecule has to reach to count as sweet.
#:
#: 0.80, matching the post-hoc filtering cascade, and **not** the 0.90 the
#: 16-Oct analysis used. The 30-Oct runs are scored by the calibrated
#: morgan + SVC AutoML winner, whose output has a hard ceiling: over all
#: 800,000 evaluations of those runs the maximum probSweet is 0.8300, 9.5% of
#: them sit between 0.82 and 0.83, and exactly one is above 0.83. At 0.90 the
#: fraction is identically zero for every configuration and the column says
#: nothing about the search.
#:
#: The ceiling is a property of the predictor, not of the molecules -- the
#: 16-Oct atom_pair + RF model reached 0.996 on the same kind of output -- so
#: sweetness values are not comparable between the two sets of runs, and a
#: threshold chosen for one does not carry to the other.
SWEET_THRESHOLD = 0.80


def frac_sweet_column(threshold=SWEET_THRESHOLD):
    """The column name `per_generation` gives the sweet-fraction at a threshold."""
    return f"frac_sweet_{int(round(threshold * 100)):03d}"

# Reference point for the 2-objective hypervolume. Both objectives are
# maximised and non-negative, so the origin is the natural shared nadir and
# keeps the volumes comparable across configurations. (The per-generation
# `pareto_front_volume` stored in the pkl uses a moving reference point and so
# is *not* comparable between runs.)
HV_REFERENCE = (0.0, 0.0)


def canonicalize(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol) if mol is not None else None


def canonical_set(smiles_iterable):
    """Canonical SMILES set, for novelty lookups in O(1)."""
    out = set()
    for s in smiles_iterable:
        can = canonicalize(s)
        if can:
            out.add(can)
    return out


def pareto_front(points):
    """
    The non-dominated subset of `points`, both coordinates maximised.

    Returns the front sorted by the first objective, ascending.
    """
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return pts.reshape(0, 2)
    order = np.lexsort((-pts[:, 1], -pts[:, 0]))
    best_y = -np.inf
    keep = []
    for i in order:
        if pts[i, 1] > best_y:
            keep.append(i)
            best_y = pts[i, 1]
    front = pts[keep]
    return front[np.argsort(front[:, 0])]


def hypervolume_2d(points, reference=HV_REFERENCE):
    """
    Hypervolume dominated by `points` over `reference`, both objectives
    maximised. Computed on the non-dominated subset by sweeping the front.
    """
    front = pareto_front(points)
    if front.size == 0:
        return np.nan
    rx, ry = reference
    front = front[(front[:, 0] > rx) & (front[:, 1] > ry)]
    if front.size == 0:
        return 0.0
    # Sweep from the largest x downwards, each point contributing the slab it
    # adds above the previous point's y.
    front = front[np.argsort(-front[:, 0])]
    volume = 0.0
    prev_y = ry
    for x, y in front:
        if y > prev_y:
            volume += (x - rx) * (y - prev_y)
            prev_y = y
    return float(volume)


#: RDKit's name for each catalogue this module offers under a short name.
#: PAINS is the pan-assay-interference set; SureChEMBL and Glaxo are the
#: medicinal-chemistry exclusion lists shipped with ChEMBL.
FILTER_CATALOGS = {
    "PAINS": FilterCatalogParams.FilterCatalogs.PAINS,
    "SureChEMBL": FilterCatalogParams.FilterCatalogs.CHEMBL_SureChEMBL,
    "Glaxo": FilterCatalogParams.FilterCatalogs.CHEMBL_Glaxo,
    "BRENK": FilterCatalogParams.FilterCatalogs.BRENK,
    "NIH": FilterCatalogParams.FilterCatalogs.NIH,
}


class StructuralAlertFilter:
    """
    Keeps the molecules that match no structural alert.

    Calling it with SMILES returns the ones that pass, which is what the
    `%pass` metric counts and what the top-molecules table filters on: an
    unfiltered top-1 can be a PAINS hit, and reporting it as the best
    candidate of a configuration would be reporting an assay artefact.

    A molecule RDKit cannot parse does not pass. Not being able to build it is
    not evidence that it is clean.
    """

    def __init__(self, filters=("PAINS", "SureChEMBL", "Glaxo")):
        unknown = [f for f in filters if f not in FILTER_CATALOGS]
        if unknown:
            raise ValueError(
                f"unknown filter(s) {unknown}; available: {sorted(FILTER_CATALOGS)}")
        self.filters = tuple(filters)
        params = FilterCatalogParams()
        for name in self.filters:
            params.AddCatalog(FILTER_CATALOGS[name])
        self.catalog = FilterCatalog(params)

    def passes(self, smiles):
        """True if this one molecule matches no alert."""
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return False
        return not self.catalog.HasMatch(mol)

    def __call__(self, smiles_iterable):
        """The subset of `smiles_iterable` that passes, in the order given."""
        return [s for s in smiles_iterable if self.passes(s)]

    def mask(self, smiles_iterable):
        """A boolean array aligned with the input, for filtering a DataFrame."""
        return np.array([self.passes(s) for s in smiles_iterable], dtype=bool)

    def __repr__(self):
        return f"<StructuralAlertFilter: {', '.join(self.filters)}>"


class SweetMetrics:
    """
    Benchmark metrics for one set of generated molecules.

    `reference_sets` maps a name to an iterable of SMILES; one novelty column
    is produced per entry (`novelty_<name>`). For sweet26 the two that matter
    are the GuacaMol pre-training set and the sweet26 positives used for
    transfer-learning fine-tuning.
    """

    def __init__(self, reference_sets=None, use_mol_filter=True,
                 filters=("PAINS", "SureChEMBL", "Glaxo"), pre_canonical=False):
        # `pre_canonical=True` when the caller has already run the reference
        # sets through `canonical_set` (and cached them): canonicalising
        # GuacaMol's 1.3M SMILES again costs minutes for nothing.
        self.reference_sets = {}
        for name, smiles in (reference_sets or {}).items():
            if pre_canonical:
                self.reference_sets[name] = set(smiles)
            else:
                print(f"Canonicalising reference set '{name}' ...")
                self.reference_sets[name] = canonical_set(smiles)
            print(f"  {name}: {len(self.reference_sets[name])} molecules")

        self.fp_gen = GetMorganGenerator(radius=2, fpSize=2048)

        # `use_mol_filter` and `filters` were accepted but never acted on, so
        # `self.mol_filter` did not exist and anything reaching for it raised
        # AttributeError -- which is what stopped the notebook before it wrote
        # its tables. The `%pass` and `top1_pass` columns of the October
        # leaderboard come from here.
        self.mol_filter = StructuralAlertFilter(filters) if use_mol_filter else None

    # ---------------------------------------------------------------- public

    def unique_molecules(self, df):
        """
        One row per canonical molecule, keeping its best probSweet evaluation.

        Adds `canonical_smiles`; drops rows RDKit cannot parse.
        """
        df = df.copy()
        df["canonical_smiles"] = df["SMILES"].map(canonicalize)
        valid = df.dropna(subset=["canonical_smiles"])
        unique = (valid.sort_values(SWEET, ascending=False)
                       .drop_duplicates("canonical_smiles", keep="first")
                       .reset_index(drop=True))
        return valid, unique

    def calculate_all(self, df, top_k=(1, 10, 100), sweet_threshold=SWEET_THRESHOLD):
        """Every metric for one repeat's COMPLETE csv."""
        n_rows = len(df)
        valid, unique = self.unique_molecules(df)

        res = {
            "n_evaluations": n_rows,
            "validity": len(valid) / n_rows if n_rows else np.nan,
            "n_unique": len(unique),
            "uniqueness": len(unique) / len(valid) if len(valid) else np.nan,
        }

        threshold_name = frac_sweet_column(sweet_threshold)
        if unique.empty:
            nan_keys = [f"top{k}_sweet" for k in top_k] + [
                "top1_quality", "quality_at_top100", threshold_name,
                "diversity", "hypervolume", "%pass", "top1_pass",
            ] + [f"novelty_{n}" for n in self.reference_sets]
            res.update({k: np.nan for k in nan_keys})
            return res

        by_sweet = unique.sort_values(SWEET, ascending=False)

        # Sweetness: mean of the top-k unique molecules.
        for k in top_k:
            res[f"top{k}_sweet"] = by_sweet[SWEET].head(k).mean()

        # Quality, both on its own and as paid for by the sweetest molecules.
        res["top1_quality"] = unique[QUALITY].max()
        res["quality_at_top100"] = by_sweet[QUALITY].head(100).mean()

        # How much of the output actually clears a usable sweetness threshold.
        res[threshold_name] = float((unique[SWEET] >= sweet_threshold).mean())

        # Internal diversity of the top-100 by sweetness.
        res["diversity"] = self._diversity(by_sweet["canonical_smiles"].head(100))

        # Novelty against each reference set, on unique molecules.
        gen = set(unique["canonical_smiles"])
        for name, ref in self.reference_sets.items():
            res[f"novelty_{name}"] = (
                sum(1 for s in gen if s not in ref) / len(gen) if ref else np.nan
            )

        # Structural alerts. `%pass` is how much of the unique output survives
        # them; `top1_pass` is the sweetness of the best molecule that does,
        # which is the one worth reporting. The gap between `top1_sweet` and
        # `top1_pass` is what the filter cost the headline number.
        if self.mol_filter is not None:
            passing = self.mol_filter.mask(unique["canonical_smiles"])
            res["%pass"] = float(passing.mean())
            res["top1_pass"] = (float(unique.loc[passing, SWEET].max())
                                if passing.any() else np.nan)
        else:
            res["%pass"] = np.nan
            res["top1_pass"] = np.nan

        # Two-objective hypervolume over the whole unique output.
        res["hypervolume"] = hypervolume_2d(unique[[SWEET, QUALITY]].to_numpy())

        return res

    def per_generation(self, df, sweet_threshold=SWEET_THRESHOLD,
                       diversity_top_k=100, generation_offset=1):
        """
        One row per generation for one repeat's COMPLETE csv.

        **Generations are renumbered to the pkl's convention.** The COMPLETE
        csv counts generations from 0 and the evolution pkl from 1, and they
        are the same hundred generations: pkl generation *g* is csv generation
        *g - 1*. Checked by matching Pareto-front objective pairs back to the
        csv rows that carry them, and by the pkl's generation 1 being the
        initial population (`decoded_success` 0, 500 individuals seen). So
        `generation_offset=1` is added here, and the returned `generation`
        column joins directly to `plotting.evolution_table`. Generation 1 is
        the initial population, which is what `initial_mean_sweet` reads.

        Which denominator each metric uses, because it is the whole difference
        between two of these columns:

        - **population** metrics (`mean_sweet`, `std_sweet`, `best_sweet`,
          `frac_sweet_090`, `composite_quality`) are over every *parseable*
          evaluation in the generation. Duplicates are kept: a molecule the EA
          holds twice occupies two slots of the 500 and counts twice towards
          the population mean. These differ slightly from the pkl's
          `objectives_mean`, which also counts the unparseable individuals at
          their worst-fitness value.
        - **molecule** metrics (`uniqueness`, `internal_diversity`,
          `novelty_*`) are over the distinct molecules of the generation,
          because they are properties of a structure, not of an evaluation.

        `hypervolume` and `nondominated_size` are not here: they belong to the
        EA's own Pareto front, which `plotting.evolution_table` reads from the
        evolution pkl. `plotting.merge_trajectories` joins the two.

        Canonicalisation runs once for the whole repeat rather than per
        generation, which is most of the cost of this function.
        """
        df = df.copy()
        df["canonical_smiles"] = df["SMILES"].map(canonicalize)

        threshold_name = frac_sweet_column(sweet_threshold)
        rows = []
        for gen, block in df.groupby(GENERATION, sort=True):
            valid = block.dropna(subset=["canonical_smiles"])
            unique = (valid.sort_values(SWEET, ascending=False)
                           .drop_duplicates("canonical_smiles", keep="first"))

            row = {
                "generation": int(gen) + generation_offset,
                "n_evaluations": len(block),
                "n_valid": len(valid),
                "validity": len(valid) / len(block) if len(block) else np.nan,
                "n_unique": len(unique),
                "uniqueness": len(unique) / len(valid) if len(valid) else np.nan,
            }

            if valid.empty:
                row.update({
                    "best_sweet": np.nan, "mean_sweet": np.nan,
                    "std_sweet": np.nan, threshold_name: np.nan,
                    "composite_quality": np.nan,
                    "best_composite_quality": np.nan,
                    "internal_diversity": np.nan,
                })
                row.update({f"novelty_{n}": np.nan for n in self.reference_sets})
                rows.append(row)
                continue

            row["best_sweet"] = float(valid[SWEET].max())
            row["mean_sweet"] = float(valid[SWEET].mean())
            # ddof=0: this is the spread of the population that existed, not an
            # estimate of a wider one it was sampled from.
            row["std_sweet"] = float(valid[SWEET].std(ddof=0))
            row[threshold_name] = float((valid[SWEET] >= sweet_threshold).mean())

            # The EA's own composite: MolQuality, the weighted aggregate of
            # MW-in-range, large rings, chirality, logP and non-toxicity
            # defined in caseStudies/sweet26.py. Named `composite_quality`
            # here because that is what it is; the CSVs call it MolQuality.
            row["composite_quality"] = float(valid[QUALITY].mean())
            row["best_composite_quality"] = float(valid[QUALITY].max())

            by_sweet = unique.sort_values(SWEET, ascending=False)
            row["internal_diversity"] = self._diversity(
                by_sweet["canonical_smiles"].head(diversity_top_k))

            gen_set = set(unique["canonical_smiles"])
            for name, ref in self.reference_sets.items():
                row[f"novelty_{name}"] = (
                    sum(1 for s in gen_set if s not in ref) / len(gen_set)
                    if ref and gen_set else np.nan
                )

            rows.append(row)

        return pd.DataFrame(rows)

    # --------------------------------------------------------------- private

    def _diversity(self, canonical_smiles):
        """Mean pairwise Tanimoto *distance* on Morgan fingerprints."""
        fps = []
        for s in canonical_smiles:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                fps.append(self.fp_gen.GetFingerprint(mol))
        if len(fps) < 2:
            return np.nan
        distances = []
        for i in range(len(fps) - 1):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
            distances.extend(1.0 - s for s in sims)
        return float(np.mean(distances)) if distances else np.nan


# --------------------------------------------------------------- aggregation

#: Metrics in the order the leaderboard reads them, and the direction that is
#: better. All of these are "higher is better" except none - kept explicit so a
#: future lower-is-better metric does not get silently mis-ranked.
METRIC_DIRECTION = {
    "top1_sweet": "max",
    "top10_sweet": "max",
    "top100_sweet": "max",
    "frac_sweet_090": "max",
    "top1_quality": "max",
    "quality_at_top100": "max",
    "hypervolume": "max",
    "diversity": "max",
    "uniqueness": "max",
    "validity": "max",
    "%pass": "max",
    "top1_pass": "max",
}


def _leaderboard_columns(df_runs, columns):
    """
    The requested columns that the table actually has, naming the ones it does
    not.

    A column asked for and quietly dropped is how `frac_sweet_090` would
    vanish from a leaderboard after the threshold moved to 0.80: the table
    still builds, one row shorter, and nothing says why.
    """
    requested = list(columns or METRIC_DIRECTION)
    present = [c for c in requested if c in df_runs.columns]
    missing = [c for c in requested if c not in df_runs.columns]
    if missing:
        print(f"[WARN] leaderboard: no such column(s) {missing}; they are left "
              f"out. Available: {sorted(df_runs.columns)}")
    return present


def degeneracy_flags(smiles_iterable, quality=None, quality_threshold=4.5,
                     element_share=0.6):
    """
    Per-molecule flags for output that games the objectives rather than
    satisfying them.

    The MolQuality aggregate rewards low logP, chirality and predicted
    non-toxicity, which a short chain of charged heteroatoms can score highly
    on while being nothing a chemist would call a molecule. Three cheap flags
    catch the shapes seen in these runs:

    no_carbon       no carbon atom at all
    one_element     one element is >= `element_share` of the heavy atoms
    quality_outlier MolQuality above a threshold set from the other configs

    Returns a DataFrame aligned with the input order.
    """
    rows = []
    for s in smiles_iterable:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            rows.append({"no_carbon": np.nan, "one_element": np.nan, "n_heavy": np.nan})
            continue
        symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        counts = pd.Series(symbols).value_counts()
        rows.append({
            "no_carbon": "C" not in counts.index,
            "one_element": bool(counts.iloc[0] / len(symbols) >= element_share),
            "n_heavy": mol.GetNumHeavyAtoms(),
        })
    out = pd.DataFrame(rows)
    if quality is not None:
        out["quality_outlier"] = np.asarray(quality) > quality_threshold
    return out


def per_run_table(runs, metrics_calculator, top_k=(1, 10, 100), verbose=True):
    """One row per repeat, across every configuration."""
    rows = []
    for name, run in runs.items():
        for ts, df in run.iter_complete():
            if verbose:
                print(f"  {name} / {ts} ({len(df)} evaluations) ...", flush=True)
            m = metrics_calculator.calculate_all(df, top_k=top_k)
            m["Config"] = name
            m["Representation"] = run.representation
            m["Regime"] = run.regime
            m["run"] = ts
            rows.append(m)
    df_all = pd.DataFrame(rows)
    lead = ["Config", "Representation", "Regime", "run"]
    return df_all[lead + [c for c in df_all.columns if c not in lead]]


def per_generation_table(runs, metrics_calculator, sweet_threshold=SWEET_THRESHOLD,
                         diversity_top_k=100, verbose=True):
    """
    One row per generation per repeat, across every configuration.

    The population-metric half of the per-generation trajectory;
    `plotting.merge_trajectories` adds the Pareto-front half from the pkls.
    """
    frames = []
    for name, run in runs.items():
        for ts, df in run.iter_complete():
            if verbose:
                print(f"  {name} / {ts} ({len(df)} evaluations) ...", flush=True)
            gen_df = metrics_calculator.per_generation(
                df, sweet_threshold=sweet_threshold,
                diversity_top_k=diversity_top_k)
            gen_df.insert(0, "Config", name)
            gen_df.insert(1, "Representation", run.representation)
            gen_df.insert(2, "Regime", run.regime)
            gen_df.insert(3, "run", ts)
            frames.append(gen_df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def final_summary_table(df_generations, sweet_column="mean_sweet"):
    """
    First and last generation of each repeat, side by side.

    Takes the merged per-generation trajectory, so `hypervolume` and
    `nondominated_size` are present. `change_sweet` is last minus first, which
    is what the EA actually moved; reading the two columns on their own hides
    that a configuration can start high and gain nothing.
    """
    rows = []
    keys = [k for k in ("Config", "Representation", "Regime", "run")
            if k in df_generations.columns]
    if not keys:
        raise ValueError("the trajectory has no Config/run columns to group by")
    for identity, block in df_generations.groupby(keys, sort=False):
        identity = identity if isinstance(identity, tuple) else (identity,)
        block = block.sort_values("generation")
        first, last = block.iloc[0], block.iloc[-1]
        row = dict(zip(keys, identity))
        row["generations"] = len(block)
        row["initial_mean_sweet"] = first.get(sweet_column)
        row["final_mean_sweet"] = last.get(sweet_column)
        row["change_sweet"] = last.get(sweet_column) - first.get(sweet_column)
        for column, out in (("hypervolume", "final_hypervolume"),
                            ("composite_quality", "final_composite_quality"),
                            ("nondominated_size", "final_nondominated_size")):
            if column in block.columns:
                row[out] = last[column]
        rows.append(row)
    return pd.DataFrame(rows)


def leaderboard(df_runs, columns=None, order=None):
    """
    Mean +/- std across repeats, one row per configuration.

    `order` fixes the row order; `columns` the metric order.
    """
    columns = _leaderboard_columns(df_runs, columns)
    agg = df_runs.groupby("Config")[columns].agg(["mean", "std"])
    if order:
        agg = agg.reindex([c for c in order if c in agg.index])
    return agg


def format_leaderboard(df_runs, columns=None, order=None, decimals=3):
    """The leaderboard as readable 'mean +/- std' strings."""
    columns = _leaderboard_columns(df_runs, columns)
    grouped = df_runs.groupby("Config")[columns]
    mean, std = grouped.mean(), grouped.std()
    out = pd.DataFrame(index=mean.index)
    for c in columns:
        out[c] = [
            f"{m:.{decimals}f} ± {s:.{decimals}f}" if pd.notna(s) else f"{m:.{decimals}f}"
            for m, s in zip(mean[c], std[c])
        ]
    if order:
        out = out.reindex([c for c in order if c in out.index])
    return out
