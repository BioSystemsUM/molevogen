"""
Loading of sweet26 molevo run artefacts.

One `SweetRun` wraps one configuration directory, e.g.

    results/sweet26/VAE_SELFIES_TFL/2026-10-16_17-56-49_sweet_mosesVAE/

A configuration holds `repeats` independent EA runs, each identified by its own
timestamp and writing its own quartet of files:

    mosesVAE_COMPLETE_<ts>.csv            every evaluated molecule, per generation
    mosesVAE_FINAL_<ts>.csv               the final population
    mosesVAE_<ts>__evolution_data.pkl     per-generation metadata, Pareto history
    mosesVAE_<ts>__stats.pkl              run statistics

Repeats are keyed by timestamp so a COMPLETE csv is always matched to the pkl
of the same run rather than to whatever sorted alphabetically alongside it.

A configuration directory can hold more than one run directory, and they are
not interchangeable: the 16-Oct runs were scored by the atom_pair + RF model
and the 30-Oct runs by the morgan + SVC AutoML winner, with the TFL decoders
fine-tuned on different positive sets. Pooling them would put two predictors
in one table, so `run_date` selects which to read and the default is the most
recent run only, never the union.
"""

import glob
import json
import os
import pickle
import re

import pandas as pd

TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


def _timestamp(path):
    """The run timestamp carried in a result filename."""
    found = TS_RE.findall(os.path.basename(path))
    return found[-1] if found else None


def read_results_csv(path):
    """The result CSVs are semicolon-separated; fall back to the sniffer."""
    try:
        df = pd.read_csv(path, sep=";")
        if df.shape[1] > 1:
            return df
    except Exception:
        pass
    return pd.read_csv(path)


class SweetRun:
    """One configuration: its config, its repeats and their artefacts."""

    def __init__(self, name, path, run_date=None):
        self.name = name
        # `path` may be a configuration directory holding one run directory per
        # execution, or already a run directory (it has the configs.json).
        if not os.path.exists(os.path.join(path, "configs.json")):
            path = self._select_run_dir(name, path, run_date)
        self.path = path
        self.config = self._load_config()

        self.csv_complete = sorted(glob.glob(os.path.join(path, "*_COMPLETE_*.csv")))
        self.csv_final = sorted(glob.glob(os.path.join(path, "*_FINAL_*.csv")))
        self.pkl_evolution = sorted(glob.glob(os.path.join(path, "*__evolution_data.pkl")))
        self.pkl_stats = sorted(glob.glob(os.path.join(path, "*__stats.pkl")))
        self.all_filtered_csv = os.path.join(path, "allFiltered.csv")

        # timestamp -> the files of that repeat
        self.repeats = {}
        for p in self.csv_complete:
            ts = _timestamp(p)
            self.repeats.setdefault(ts, {})["complete"] = p
        for key, paths in (("final", self.csv_final),
                           ("evolution", self.pkl_evolution),
                           ("stats", self.pkl_stats)):
            for p in paths:
                ts = _timestamp(p)
                if ts in self.repeats:
                    self.repeats[ts][key] = p

    @staticmethod
    def _select_run_dir(name, path, run_date=None):
        """
        The run directory to read inside a configuration directory.

        `run_date` is a prefix of the directory name, so "2026-10-30" takes
        that day's run and a full "2026-10-30_16-55-51" one exact run. With no
        `run_date` the most recent run is taken and the others are named, so a
        stale comparison is visible in the output rather than silent.
        """
        runs = sorted(d for d in glob.glob(os.path.join(path, "*"))
                      if os.path.isdir(d) and TS_RE.match(os.path.basename(d)))
        if not runs:
            return path

        if run_date:
            matching = [d for d in runs
                        if os.path.basename(d).startswith(str(run_date))]
            if not matching:
                available = ", ".join(os.path.basename(d) for d in runs)
                raise FileNotFoundError(
                    f"{name}: no run directory starting with '{run_date}'. "
                    f"Available: {available}"
                )
            if len(matching) > 1:
                print(f"[WARN] {name}: '{run_date}' matches {len(matching)} run "
                      f"directories; using {os.path.basename(matching[-1])}")
            return matching[-1]

        if len(runs) > 1:
            ignored = ", ".join(os.path.basename(d) for d in runs[:-1])
            print(f"[WARN] {name}: {len(runs)} run directories, using the most "
                  f"recent ({os.path.basename(runs[-1])}); ignoring {ignored}. "
                  f"Pass run_date=... to choose.")
        return runs[-1]

    # Identity -------------------------------------------------------------

    @property
    def representation(self):
        return "SELFIES" if "SELFIES" in self.name.upper() else "SMILES"

    @property
    def regime(self):
        """TFL = decoder fine-tuned on the sweet26 positives; PRIOR = GuacaMol only."""
        return "TFL" if "TFL" in self.name.upper() else "PRIOR"

    # Artefacts ------------------------------------------------------------

    def _load_config(self):
        config_path = os.path.join(self.path, "configs.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                return json.load(f)
        return {}

    def get_summary(self):
        operators = self.config.get("operators", {})
        mutation = operators.get("mutation", {})
        gaussian_rate = next(
            (op.get("rate") for op in mutation.get("operators", [])
             if op.get("type") == "GaussianMutation"),
            None,
        )
        # Which predictor scored the run and which decoder generated it: two
        # runs of the same configuration differ in exactly these, so a
        # configurations table without them cannot be told apart.
        sweet_model = self.config.get("sweetCheckpoint")
        return {
            "Config": self.name,
            "Run": os.path.basename(self.path.rstrip(os.sep)),
            "Representation": self.representation,
            "Regime": self.regime,
            "Sweet model": os.path.basename(sweet_model) if sweet_model else None,
            "Decoder": os.path.basename(
                str(self.config.get("deepmolgen_results_dir", "")).rstrip("/")) or None,
            "Algorithm": self.config.get("algorithm"),
            "Objectives": self.config.get("num_objectives"),
            "Generations": self.config.get("generations"),
            "Pop size": self.config.get("init_pop_size"),
            "Repeats": len(self.csv_complete),
            "Checkpoint": self.config.get("checkpoint_epoch"),
            "Mut prob": mutation.get("probability"),
            "Gauss rate": gaussian_rate,
            "Cross prob": operators.get("crossover", {}).get("probability"),
            "Temperature": self.config.get("temperature"),
        }

    def load_complete(self, ts=None):
        """The COMPLETE csv of one repeat (the first one by default)."""
        path = self.repeats[ts]["complete"] if ts else self.csv_complete[0]
        return read_results_csv(path)

    def iter_complete(self):
        """(timestamp, dataframe) for every repeat, in timestamp order."""
        for ts in sorted(self.repeats):
            path = self.repeats[ts].get("complete")
            if path:
                yield ts, read_results_csv(path)

    def load_evolution(self, ts):
        with open(self.repeats[ts]["evolution"], "rb") as f:
            return pickle.load(f)

    def iter_evolution(self):
        for ts in sorted(self.repeats):
            if "evolution" in self.repeats[ts]:
                yield ts, self.load_evolution(ts)

    def __repr__(self):
        return f"<SweetRun: {self.name} ({len(self.csv_complete)} repeats)>"


def load_runs(results_root, config_names, run_date=None):
    """
    `{name: SweetRun}` for the given configuration directory names.

    `run_date` picks which execution to read inside each configuration (see
    `SweetRun._select_run_dir`); it is the same switch as `RUN_DATE` in the
    post-hoc notebook and should hold the same value, so the two notebooks
    describe the same molecules.
    """
    runs = {}
    for name in config_names:
        path = os.path.join(str(results_root), name)
        if not os.path.isdir(path):
            print(f"[WARN] missing configuration directory: {path}")
            continue
        run = SweetRun(name, path, run_date=run_date)
        if not run.csv_complete:
            print(f"[WARN] {name}: no COMPLETE csv under {run.path}")
        runs[name] = run
    return runs
