"""
Sweetness objective for the EA, over a trained DeepMol model.

This file is now a thin wrapper. All the scoring machinery -- checkpoint
resolution, the standardize/featurize/predict path, and the worker process
that runs it in the `deepmol` env -- lives in

    predictiveModels/sweet2026/sweetness_predictor.py

which the TFL metric (deepmolgen/metrics/biological/sweetness26.py) also calls.
One implementation, so the EA and the training metric cannot drift apart:
scoring the same molecule in both places gives the same number by
construction, not by two files agreeing to keep doing the same thing.

What is left here is the part that is specific to the EA: reading the run
config's sweet* keys, and the EvaluationFunction interface the problem
expects.
"""

import os
import sys

import numpy as np

from .base import EvaluationFunction

# The predictor is a plain module in the model folder, not an importable
# package -- same arrangement as h37rv_reg_deployment/reg_api.py, which the
# h37rv metric reaches the same way.
_SWEET2026_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "predictiveModels", "sweet2026",
    )
)
if _SWEET2026_PATH not in sys.path:
    sys.path.append(_SWEET2026_PATH)

from sweetness_predictor import (  # type: ignore[import]  # noqa: E402
    MODEL_PATH as WINNING_MODEL_PATH,
    SweetnessPredictor,
    resolve_checkpoint,
)


# ----------------------------------------------------------------------------
# Which model the objective is scored against.
#
# Left None on purpose, so a run that does not say stops at the first
# evaluation instead of quietly optimizing against whichever model happened to
# be the default. The October AutoML search has since finished and
# sweetness_predictor.MODEL_PATH names its winner:
#
#   20261029_sim02_clean/20261029_202336_sweet_automl_sim02_par_morgan_SVC
#     best_pipeline_morgan_SVC          valid F1 0.8149, test F1 0.8288
#
# To use it, set these two keys in the run config rather than editing here:
#
#   sweetCheckpoint:  20261029_sim02_clean/20261029_202336_sweet_automl_sim02_par_morgan_SVC
#   sweetModelSubdir: best_pipeline_morgan_SVC
# ----------------------------------------------------------------------------
DEFAULT_CHECKPOINT = None

# The manual pipeline writes rf_model/; automl writes best_pipeline_<...>/ and
# models_<...>/trial_N/.
DEFAULT_MODEL_SUBDIR = "rf_model"


class DeepMolSweetness:
    """
    Scores sweetness probability for SMILES or RDKit Mols.

    Kept as a class of its own, rather than folded into the EvaluationFunction
    below, because it owns a worker process: a case study that wants scores
    without an EA around it can use this directly, and close() has one home.
    """

    def __init__(self, checkpoint=None, threshold=None, n_jobs=4,
                 model_subdir=DEFAULT_MODEL_SUBDIR, python_executable=None,
                 startup_timeout=600, score_timeout=1800, log_path=None):
        """
        checkpoint        Run directory or run id. Defaults to
                          DEFAULT_CHECKPOINT, which is None -- see above.
        threshold         If set, scores below it collapse to worst_fitness.
                          Left None the raw probability is returned, which is
                          what an EA wants: a continuous gradient to climb.
                          Each run's config.json records the threshold its
                          reported metrics used; that is for reading metrics,
                          not a default to quietly apply to the objective.
        model_subdir      Folder holding the saved model in the run directory.
        """
        checkpoint = checkpoint if checkpoint is not None else DEFAULT_CHECKPOINT
        if checkpoint is None:
            raise ValueError(
                "No checkpoint given. Set sweetCheckpoint (and "
                "sweetModelSubdir) in the run config, pass checkpoint=..., or "
                "set DEFAULT_CHECKPOINT in sweetnessDeepMol.py. The AutoML "
                f"winner is {WINNING_MODEL_PATH.parent.name} / "
                f"{WINNING_MODEL_PATH.name}."
            )

        # Resolved here, in this env, so a wrong path fails now with a clear
        # message rather than as a worker that will not start.
        self.checkpoint_dir = resolve_checkpoint(checkpoint)
        self.model_subdir = model_subdir
        model_path = self.checkpoint_dir / model_subdir
        if not model_path.exists():
            raise FileNotFoundError(
                f"No model at {model_path}. For an automl run, sweetModelSubdir "
                "must name a pipeline folder (best_pipeline_<feat>_<model>/ or "
                "models_<feat>_<model>/trial_N/), not the run root: the run "
                "config names no featurizer because Optuna picks one per trial."
            )

        # Sweetness is maximized, so a molecule we cannot score gets 0.0 --
        # same convention as the other sweetness evaluation functions.
        self.predictor = SweetnessPredictor(
            model_path=model_path,
            threshold=threshold,
            worst_fitness=0.0,
            n_jobs=n_jobs,
            python_executable=python_executable,
            startup_timeout=startup_timeout,
            score_timeout=score_timeout,
            log_path=log_path,
        )

    @property
    def threshold(self):
        return self.predictor.threshold

    @property
    def worst_fitness(self):
        return self.predictor.worst_fitness

    def calculate_scores(self, smiles_list):
        """
        Scores a batch, returning one probability per input in the order given.

        Batched because an EA evaluates a whole population at a time:
        featurizing the batch in one pass costs ~8 ms per molecule against
        ~65 ms looping one at a time.
        """
        if smiles_list is None or len(smiles_list) == 0:
            return np.array([])
        return self.predictor.calculate_scores(smiles_list)

    def calculate_score(self, smiles_or_mol):
        """Single-molecule score, for parity with the docking engine."""
        return self.predictor.calculate_score(smiles_or_mol)

    def describe(self):
        return self.predictor.describe()

    def close(self):
        """Shuts the worker down. Safe to call repeatedly."""
        self.predictor.close()

    def method_str(self):
        return f"Sweetness_DeepMol_{self.checkpoint_dir.name}"


class SweetnessDeepMol(EvaluationFunction):
    """
    Sweetness objective over a trained DeepMol model.

    The EA passes RDKit Mols when batched and a SMILES string when not (see
    chemicalProblem._evaluate_solution_batch / _single), and Mols can be None
    for molecules the generator produced that do not parse. The engine accepts
    all three.
    """

    def __init__(self, configs=None, checkpoint=None, threshold=None, **kwargs):
        super(SweetnessDeepMol, self).__init__(maximize=True, worst_fitness=0.0)

        configs = configs or {}

        # Explicit arguments win, then the run config, then the module default.
        # Config-driven so the checkpoint can be switched from a YAML without
        # editing code -- useful when comparing runs.
        if checkpoint is None:
            checkpoint = configs.get("sweetCheckpoint")
        if threshold is None:
            threshold = configs.get("sweetThreshold")

        if "sweetNJobs" in configs:
            kwargs.setdefault("n_jobs", int(configs["sweetNJobs"]))
        if "sweetModelSubdir" in configs:
            kwargs.setdefault("model_subdir", str(configs["sweetModelSubdir"]))

        self.engine = DeepMolSweetness(checkpoint=checkpoint, threshold=threshold, **kwargs)

    def _get_fitness_single(self, candidate):
        return self.engine.calculate_score(candidate)

    def _get_fitness_batch(self, listMols):
        return self.engine.calculate_scores(listMols)

    def copy(self):
        """
        Shares the engine instead of building a new one: a copy that spawned a
        second worker would pay the 12 s load again and hold a duplicate model
        in memory for no benefit.
        """
        return self

    def close(self):
        self.engine.close()

    def method_str(self):
        return "Sweetness Prediction (DeepMol)"

    def short_str(self):
        return "probSweet"
