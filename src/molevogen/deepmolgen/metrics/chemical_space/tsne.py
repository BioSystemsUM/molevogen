from __future__ import annotations

import os
import time
from typing import Any, List, Optional, Tuple

import numpy as np
from rdkit.Chem import rdFingerprintGenerator

from ..base import baseMetric
from ..utils import cleanGeneratedMol, compute_morgan_fps_np
from ...figures import plot_tsne_scatter


class chemicalSpaceTSNE(baseMetric):
    """
    t-SNE chemical space visualization with training + generated molecules.

    The training embedding is computed once (via openTSNE) and cached so the
    blue reference points stay fixed across epochs.  Generated molecules are
    projected via ``openTSNE.TSNEEmbedding.transform()`` which optimises their
    positions using the t-SNE objective — novel molecules **can** appear
    outside the training cloud.
    """

    def __init__(
        self,
        sampleQuantity: int = 2048,
        epochTrigger: int = 10,
        finalOnly: bool = False,
        fp_radius: int = 2,
        fp_bits: int = 2048,
        perplexity: int = 30,
        random_state: int = 42,
        max_samples_training: int = 10000,
        **kwargs,
    ):
        super(chemicalSpaceTSNE, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.perplexity = perplexity
        self.random_state = random_state
        self.max_samples_training = max_samples_training
        self._morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.fp_radius, fpSize=self.fp_bits
        )
        # Cached openTSNE embedding object (has .transform())
        self._cached_embedding = None  # openTSNE.TSNEEmbedding
        self._cached_train_tsne: Optional[np.ndarray] = None
        self._cached_perplexity: Optional[int] = None

    def _compute_fingerprints_np(
        self, smiles_list: List[str]
    ) -> Tuple[Optional[np.ndarray], List[int]]:
        """Return (X_float32, kept_idx). Delegates to shared utility."""
        return compute_morgan_fps_np(smiles_list, self._morgan_gen, dtype=np.float32)

    def eval(
        self,
        currentEpoch: int,
        model: "Any",
        listMolecules: Optional[List[Any]] = None,
        isFinalEpoch: bool = False,
    ):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        if not self.finalOnly and ((currentEpoch % self.epochTrigger) != 0 or currentEpoch == 0):
            return None
        return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model: "Any", listMolecules: Optional[List[Any]] = None):
        if listMolecules is None:
            listMolecules = []
        np.random.seed(self.random_state)

        # --- Generate molecules for this epoch ---
        print(f"\t\t\t[t-SNE] Generating {self.sampleQuantity} molecules...")
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
        cleanedMOLS = [cleanGeneratedMol(m, model.notation) for m in generatedMOLS]
        genSMILES = model.notation.toSMILES(cleanedMOLS)

        t0 = time.perf_counter()
        X_gen, _gen_keep_idx = self._compute_fingerprints_np(genSMILES)
        if X_gen is None or X_gen.shape[0] < 10:
            return {"error": "Insufficient generated molecules for t-SNE analysis"}
        # Narrow type for analyzers: X_gen must be an ndarray here
        assert X_gen is not None

        # --- Build or reuse the fixed training embedding ---
        if self._cached_embedding is None:
            print(
                f"\t\t\t[t-SNE] Epoch {currentEpoch}: Building fixed training embedding (openTSNE)"
            )

            if hasattr(model, "listMOLStrain") and model.listMOLStrain is not None:
                training_mols = model.listMOLStrain
                print(f"\t\t\t[t-SNE] Training molecules: {len(training_mols)}")
            else:
                training_mols = listMolecules
                print(f"\t\t\t[t-SNE] WARNING: Using fallback molecules: {len(training_mols)}")

            trainSMILES = model.notation.toSMILES(training_mols)

            if len(trainSMILES) > self.max_samples_training:
                rng = np.random.RandomState(self.random_state)
                selected_indices = rng.choice(
                    len(trainSMILES), size=self.max_samples_training, replace=False
                )
                trainSMILES = [trainSMILES[i] for i in selected_indices]
                print(
                    f"\t\t\t[t-SNE] Sampled {self.max_samples_training} from {len(training_mols)} training molecules"
                )

            X_train, _train_keep_idx = self._compute_fingerprints_np(trainSMILES)
            if X_train is None or X_train.shape[0] < 10:
                return {"error": "Insufficient training molecules for t-SNE analysis"}

            actual_perplexity = min(self.perplexity, (X_train.shape[0] - 1) // 3)
            if actual_perplexity < 5:
                actual_perplexity = 5

            print(
                f"\t\t\t[t-SNE] Fitting openTSNE on {X_train.shape[0]} training molecules (perplexity={actual_perplexity})..."
            )

            t1 = time.perf_counter()
            try:
                from openTSNE import TSNE as openTSNE_TSNE

                tsne = openTSNE_TSNE(
                    n_components=2,
                    perplexity=actual_perplexity,
                    random_state=self.random_state,
                    n_iter=1000,
                    n_jobs=-1,
                    verbose=False,
                )
                embedding = tsne.fit(X_train)
                X_train_tsne = np.array(embedding)
                print(f"\t\t\t[t-SNE] Training embedding built in {time.perf_counter() - t1:.1f}s")
            except Exception as e:
                print(f"\t\t\t[t-SNE] Failed: {e}")
                return {"error": f"t-SNE computation failed: {e}"}

            # Cache the openTSNE embedding (supports .transform())
            self._cached_embedding = embedding
            self._cached_train_tsne = X_train_tsne
            self._cached_perplexity = actual_perplexity
        else:
            assert self._cached_train_tsne is not None
            assert self._cached_perplexity is not None
            print(
                f"\t\t\t[t-SNE] Epoch {currentEpoch}: Reusing cached training embedding "
                f"({self._cached_train_tsne.shape[0]} training points)"
            )
            X_train_tsne = self._cached_train_tsne
            actual_perplexity = self._cached_perplexity

        # --- Project generated molecules via openTSNE transform ---
        # X_gen asserted non-None above
        print(
            f"\t\t\t[t-SNE] Projecting {X_gen.shape[0]} generated molecules via openTSNE transform..."
        )
        t2 = time.perf_counter()
        X_gen_tsne = np.array(self._cached_embedding.transform(X_gen))
        print(
            f"\t\t\t[t-SNE] Projection done in {time.perf_counter() - t2:.1f}s "
            f"(FPs: {time.perf_counter() - t0:.1f}s total)"
        )

        # --- Plot & compute overlap ---
        results_dir = model.config.get("resultsDir", ".")
        os.makedirs(results_dir, exist_ok=True)
        plot_path = os.path.join(results_dir, f"tsne_epoch_{currentEpoch}.png")

        stats_text = (
            f"Generated: {X_gen.shape[0]} molecules\n"
            f"Training (MTB): {X_train_tsne.shape[0]} molecules\n"
            f"Perplexity: {actual_perplexity}\n"
            f"Total molecules: {X_train_tsne.shape[0] + X_gen.shape[0]}"
        )

        print(f"\t\t\t[t-SNE] Saving plot → {plot_path}")
        plot_tsne_scatter(
            X_train_tsne,
            X_gen_tsne,
            plot_path,
            currentEpoch,
            training_label="Training (MTB < 10μM)",
            gen_label="Generated",
            stats_text=stats_text,
        )

        from scipy.spatial.distance import cdist

        if len(X_gen_tsne) > 0 and len(X_train_tsne) > 0:
            min_distances = cdist(X_gen_tsne, X_train_tsne).min(axis=1)
            overlap_2d = float((min_distances < 1.0).sum()) / len(min_distances) * 100.0
        else:
            overlap_2d = 0.0

        result = {
            "tsne_plot_path": plot_path,
            "generated_count": int(X_gen.shape[0]),
            "training_count": int(X_train_tsne.shape[0]),
            "total_molecules": int(X_train_tsne.shape[0] + X_gen.shape[0]),
            "perplexity_used": int(actual_perplexity),
            "overlap_2d_percentage": float(overlap_2d),
            "epoch": int(currentEpoch),
        }

        print(f"\t\t\t[t-SNE] Analysis complete - 2D overlap: {overlap_2d:.1f}%")
        return result

    def name(self):
        return "chemical_space_tsne"


def chemicalSpaceTSNEEvery5(**kwargs):
    """t-SNE chemical space - runs at final epoch only.
    Per-epoch t-SNE is O(n² log n), non-deterministic, and can't track progression reliably.
    Use chemicalSpaceUMAPStable for per-epoch chemical space tracking."""
    return chemicalSpaceTSNE(epochTrigger=5, finalOnly=True, **kwargs)


def chemicalSpaceTSNEEvery20():
    """t-SNE chemical space - runs at final epoch only (epoch trigger ignored).
    Per-epoch t-SNE is O(n² log n), non-deterministic, and can't track progression reliably.
    Use chemicalSpaceUMAPStable for per-epoch chemical space tracking."""
    return chemicalSpaceTSNE(epochTrigger=20, finalOnly=True)


def chemicalSpaceTSNEFinalOnly():
    """Chemical space t-SNE analysis only at final epoch"""
    return chemicalSpaceTSNE(finalOnly=True)
