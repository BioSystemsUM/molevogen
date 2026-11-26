from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from ..base import baseMetric
from ..utils import cleanGeneratedMol
from ...torcha.base_model import baseModel

import molevogen as _molevogen_pkg
_DEFAULT_SWEET_PATH = os.path.join(
    os.path.dirname(_molevogen_pkg.__file__),
    'molevo', 'predictiveModels', 'sweet2026'
)


class sweetness26Metric(baseMetric):
    """
    Tracks P(sweet) of generated molecules during training, using the
    morgan + SVC model behind sweet2026/sweetness_predictor.py
    (October 2026 AutoML winner, similarity split th 0.2, test F1 0.9779).

    Named apart from the older `sweetnessMetric` in sweetness.py, which scored
    against an HTTP API that no longer exists -- its predict() import is
    commented out, so it raises NameError on the first epoch that triggers it.
    Two classes of the same name could not both be exported, and the config
    key is resolved by name (parameters.py: getattr(metrics, metricName)), so
    a shared name would silently keep pointing at the broken one.

    Does NOT need deepmol in the training env: the predictor spawns a worker
    under the deepmol env's interpreter when its own cannot import deepmol.
    See sweetness_predictor.py.

    Returns a flat array of scores, one per generated molecule, which is what
    figures/biological.py:plot_sweetness_evolution and figures/training.py
    read from "sweetness_eval". Molecules that cannot be scored get 0.0.
    """

    def __init__(self, sampleQuantity=1024, sweet_model_path=None,
                 checkpoint=None, threshold=None, n_jobs=4, **kwargs):
        """
        sweet_model_path  Folder holding sweetness_predictor.py.
        checkpoint        Model folder or run id, passed through to the
                          predictor. None uses its default (the atom_pair + RF
                          winner).
        threshold         Left None on purpose: the raw probability is tracked,
                          so the curve shows the distribution shifting rather
                          than a step at an arbitrary cut. The plotters derive
                          their own "% above 0.5" from the scores.
        n_jobs            Featurization workers inside the predictor.
        """
        super(sweetness26Metric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity
        self.sweet_model_path = sweet_model_path or _DEFAULT_SWEET_PATH
        self.checkpoint = checkpoint
        self.threshold = threshold
        self.n_jobs = n_jobs
        self.predictor = None

    def _initialize_predictor(self):
        """
        Built on first use, then kept: in worker mode the predictor holds a
        live process that paid ~12 s to import deepmol, and rebuilding it each
        epoch would pay that again and leak a process a run.
        """
        if self.predictor is not None:
            return

        if self.sweet_model_path not in sys.path:
            sys.path.append(self.sweet_model_path)
        try:
            from sweetness_predictor import SweetnessPredictor  # type: ignore[import]
        except ImportError as e:
            print(f"\t\t\tWarning: could not import sweetness_predictor from "
                  f"{self.sweet_model_path}: {e}")
            raise

        kwargs = {"n_jobs": self.n_jobs, "threshold": self.threshold}
        if self.checkpoint is not None:
            kwargs["model_path"] = self.checkpoint
        self.predictor = SweetnessPredictor(**kwargs)

        info = self.predictor.describe()
        print(f"\t\t\tSweetness predictor ready [{info.get('backend')}]: "
              f"{os.path.basename(info.get('model', '?'))}")

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        self._initialize_predictor()
        if self.predictor is None:
            raise RuntimeError("Sweetness predictor is not initialized")

        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
        cleanedMOLS = [cleanGeneratedMol(mol, model.notation) for mol in generatedMOLS]
        generatedSMILES = model.notation.toSMILES(cleanedMOLS)

        scores = self.predictor.calculate_scores(generatedSMILES)
        scores = np.asarray(scores, dtype=float)

        # Unscorable molecules already come back as worst_fitness (0.0); this
        # only guards against a model that could return a negative.
        scores[scores < 0.0] = 0.0

        scored = scores > 0.0
        if scored.any():
            print(f"\t\t\tSweetness (epoch {currentEpoch}): "
                  f"mean P(sweet) {scores[scored].mean():.3f} over "
                  f"{int(scored.sum())}/{len(scores)} scored, "
                  f"{(scores > 0.5).mean() * 100:.1f}% above 0.5")
        else:
            print(f"\t\t\tSweetness (epoch {currentEpoch}): "
                  f"nothing scorable out of {len(scores)} generated")

        return scores

    def name(self):
        # Kept as the old name so the existing plotters pick the series up.
        return "sweetness_eval"

    def close(self):
        """Releases the worker process, if there is one."""
        if self.predictor is not None:
            try:
                self.predictor.close()
            except Exception:
                pass
            self.predictor = None

    def __getstate__(self):
        # The predictor is deliberately absent: it may own a subprocess, which
        # is not picklable and must not be shared across a checkpoint reload.
        return {
            "sampleQuantity": self.sampleQuantity,
            "epochTrigger": self.epochTrigger,
            "sweet_model_path": self.sweet_model_path,
            "checkpoint": self.checkpoint,
            "threshold": self.threshold,
            "n_jobs": self.n_jobs,
        }

    def __setstate__(self, params):
        self.sampleQuantity = params["sampleQuantity"]
        self.epochTrigger = params["epochTrigger"]
        self.sweet_model_path = params.get("sweet_model_path", _DEFAULT_SWEET_PATH)
        self.checkpoint = params.get("checkpoint")
        self.threshold = params.get("threshold")
        self.n_jobs = params.get("n_jobs", 4)
        self.predictor = None


def sweetness26Every1():
    """P(sweet) of generated molecules every epoch"""
    return sweetness26Metric(epochTrigger=1)


def sweetness26Every5():
    """P(sweet) of generated molecules every 5 epochs"""
    return sweetness26Metric(epochTrigger=5)


def sweetness26Every10():
    """P(sweet) of generated molecules every 10 epochs"""
    return sweetness26Metric(epochTrigger=10)


def sweetness26FinalOnly():
    """P(sweet) of generated molecules only at the final epoch"""
    return sweetness26Metric(epochTrigger=-1)
