from __future__ import annotations

import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from ..base import baseMetric
from ..utils import cleanGeneratedMol, compute_morgan_fps_np
from ...figures import plot_umap_scatter


# Suppress common UMAP warnings
warnings.filterwarnings(
    "ignore",
    message=r".*gradient function is not yet implemented for jaccard.*",
    category=UserWarning,
    module=r"umap\.umap_",
)


class chemicalSpaceUMAPStable(baseMetric):
    """
    Paper-ready UMAP chemical space:
      • ECFP4 (radius=2), binary; UMAP metric='jaccard' (Tanimoto for bits)
      • Fit once on K landmarks; project FULL TRAIN once for stable background
      • Each checkpoint: transform generated into same frame
      • Report Tanimoto coverage at fixed thresholds and TRAIN-calibrated percentiles
      • NaN-safe filtering; seeds fixed for reproducibility
    """

    def __init__(
        self,
        sampleQuantity: int = 2048,
        epochTrigger: int = 10,
        finalOnly: bool = False,
        landmarkSize: Optional[int] = None,
        samplingStrategy: str = "kmeans_medoids",
        random_state: int = 42,
        fp_radius: int = 2,
        fp_bits: int = 2048,
        tanimoto_thresholds: Tuple[float, ...] = (0.4, 0.6, 0.7, 0.8),
        compute_train_percentiles: bool = True,
        landmark_presample: int = 200_000,
        transform_chunk: int = 50_000,
        bg_subsample: int = 0,
        plot_gen_cap: int = 0,
        use_full_tanimoto: bool = True,
        n_jobs: int = -1,
        fp_cache_path: str = "",
        **kwargs,
    ):
        super(chemicalSpaceUMAPStable, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly
        self.landmarkSize = landmarkSize
        self.samplingStrategy = samplingStrategy
        self.random_state = random_state
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.tanimoto_thresholds = tuple(sorted(set(tanimoto_thresholds)))
        self.compute_train_percentiles = compute_train_percentiles
        self.landmark_presample = int(landmark_presample)
        self.transform_chunk = int(transform_chunk)
        self.bg_subsample = int(bg_subsample)
        self.plot_gen_cap = int(plot_gen_cap)
        self.use_full_tanimoto = use_full_tanimoto
        self.n_jobs = n_jobs
        self.fp_cache_path = fp_cache_path

        self._cache_initialized = False
        self._cached_train_smiles_full: Optional[List[str]] = None

        self._landmark_idx: Optional[np.ndarray] = None
        self._landmark_train_indices: Optional[np.ndarray] = None
        self._X_landmarks: Optional[np.ndarray] = None
        self._umap = None
        self._Y_landmarks: Optional[np.ndarray] = None
        self._Y_train_full: Optional[np.ndarray] = None

        self._train_rdkit_fps_landmarks: Optional[List[Any]] = None
        self._train_rdkit_fps_full: Optional[List[Any]] = None
        self._train_nn_percentiles: Optional[Dict[int, float]] = None
        self._morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.fp_radius, fpSize=self.fp_bits
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        # RDKit FingerprintGenerator64 and UMAP objects are not picklable
        state.pop("_morgan_gen", None)
        state.pop("_umap", None)
        state.pop("_train_rdkit_fps_landmarks", None)
        state.pop("_train_rdkit_fps_full", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.fp_radius, fpSize=self.fp_bits
        )
        self._umap = None
        self._train_rdkit_fps_landmarks = None
        self._train_rdkit_fps_full = None

    # ---------- helpers ----------

    def _suggest_landmark_size(self, n_train: int) -> int:
        if n_train <= 50_000:
            k, cap = int(0.10 * n_train), 8_000
        elif n_train <= 300_000:
            k, cap = int(0.06 * n_train), 8_000
        else:
            k, cap = int(0.03 * n_train), 10_000
        k = max(k, min(2_000, n_train))
        return int(min(k, cap, n_train))

    def _compute_fingerprints_np(
        self, smiles_list: List[str]
    ) -> Tuple[Optional[np.ndarray], List[int]]:
        """Return (X_bool, kept_idx). Delegates to shared utility."""
        print_every = 50_000 if len(smiles_list) >= 50_000 else 0
        return compute_morgan_fps_np(
            smiles_list, self._morgan_gen, dtype=bool, print_every=print_every
        )

    def _compute_fingerprints_rdkit(self, smiles_list: List[str]) -> List[Any]:
        rd_fps = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            rd_fps.append(self._morgan_gen.GetFingerprint(mol))
        return rd_fps

    def _kmeans_nearest_indices(
        self, X: np.ndarray, k: int, pca_dims: int = 50, batch_size: int = 8192
    ) -> np.ndarray:
        """PCA→MiniBatchKMeans(k)→nearest member per centroid (indices into X)."""
        from threadpoolctl import threadpool_limits
        from scipy.sparse import csr_matrix
        from sklearn.decomposition import TruncatedSVD
        from sklearn.cluster import MiniBatchKMeans

        rng = np.random.RandomState(self.random_state)
        n = X.shape[0]

        if n > self.landmark_presample:
            presel = rng.choice(n, size=self.landmark_presample, replace=False)
            X_work = csr_matrix(X[presel], dtype=np.float32)
            print(f"\t\t\t[Landmarks] Presample {self.landmark_presample}/{n} for SVD+KMeans.")
        else:
            presel = None
            X_work = csr_matrix(X, dtype=np.float32)
            print(f"\t\t\t[Landmarks] Using full set ({n}) for SVD+KMeans.")

        assert X_work is not None
        n_cols = X_work.shape[1]  # type: ignore[index]
        t0 = time.perf_counter()
        # Limit BLAS threads to 1 to prevent OpenBLAS deadlock when
        # multiple training processes compute SVD concurrently.
        with threadpool_limits(limits=1, user_api="blas"):
            if n_cols > pca_dims:
                svd = TruncatedSVD(n_components=pca_dims, random_state=self.random_state)
                Xp = svd.fit_transform(X_work).astype(np.float32, order="C")
                print(
                    f"\t\t\t[Landmarks] TruncatedSVD→{pca_dims} dims in {time.perf_counter() - t0:.1f}s"
                )
            else:
                Xp = np.asarray(X_work.toarray(), dtype=np.float32, order="C")
                print(f"\t\t\t[Landmarks] SVD skipped (d={n_cols} ≤ {pca_dims}).")

        t1 = time.perf_counter()
        mbk = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            max_iter=100,
            n_init="auto",
            random_state=self.random_state,
        )
        labels = mbk.fit_predict(Xp)
        C = mbk.cluster_centers_
        print(f"\t\t\t[Landmarks] MiniBatchKMeans k={k} in {time.perf_counter() - t1:.1f}s")

        idx = np.arange(Xp.shape[0])
        medoids_pres = np.empty(k, dtype=np.int64)
        for c in range(k):
            members = idx[labels == c]
            if members.size == 0:
                medoids_pres[c] = rng.randint(0, Xp.shape[0])
                continue
            dif = Xp[members] - C[c]
            medoids_pres[c] = members[np.argmin((dif * dif).sum(axis=1))]

        return presel[medoids_pres] if presel is not None else medoids_pres

    def _select_landmarks(self, X: np.ndarray, k: int) -> np.ndarray:
        rng = np.random.RandomState(self.random_state)
        try:
            if self.samplingStrategy == "kmeans_medoids":
                print(
                    "\t\t\t[Landmarks] Strategy: MiniBatchKMeans+nearest (compat: 'kmeans_medoids')."
                )
                return self._kmeans_nearest_indices(X, k)
            elif self.samplingStrategy == "random":
                print("\t\t\t[Landmarks] Strategy: random.")
                return rng.choice(X.shape[0], size=k, replace=False)
            else:
                print("\t\t\t[Landmarks] Strategy: MiniBatchKMeans+nearest (default).")
                return self._kmeans_nearest_indices(X, k)
        except Exception as e:
            print(f"\t\t\t[Landmarks] Fast selector failed ({e}); falling back to random.")
            return rng.choice(X.shape[0], size=k, replace=False)

    # ---------- initialization ----------

    def _initialize_training_cache(self, model: "Any", listMolecules: List[Any]):
        if self._cache_initialized:
            return

        np.random.seed(self.random_state)
        print(
            f"\t\t\t[UMAP] Initializing stable frame (Jaccard on ECFP4 {self.fp_bits} bits, seed={self.random_state})"
        )

        if hasattr(model, "listMOLStrain") and model.listMOLStrain is not None:
            full_training_mols = model.listMOLStrain
            # type: ignore[arg-type]
            print(f"\t\t\t[TRAIN] Raw molecules: {len(full_training_mols)}")
        else:
            full_training_mols = listMolecules
            print(f"\t\t\t[TRAIN] WARNING: Using fallback molecules: {len(full_training_mols)}")

        self._cached_train_smiles_full = model.notation.toSMILES(full_training_mols)
        assert self._cached_train_smiles_full is not None
        print(f"\t\t\t[TRAIN] SMILES extracted: {len(self._cached_train_smiles_full)}")

        n_full = len(self._cached_train_smiles_full)
        # landmark_presample controls how many molecules the KMeans sees when
        # selecting landmarks — needs to be large for the UMAP frame to represent
        # the full chemical space diversity.
        _n_fp = self.landmark_presample if 0 < self.landmark_presample < n_full else n_full

        # --- FP cache: load from disk if available; otherwise compute and save.
        #     A file lock prevents parallel pipelines from all computing simultaneously
        #     when the cache doesn't exist yet (double-checked locking pattern). ---
        import fcntl

        _cache_key = (
            f"r{self.fp_radius}_b{self.fp_bits}_n{_n_fp}_s{self.random_state}_nfull{n_full}"
            if self.fp_cache_path
            else ""
        )

        def _try_load_cache():
            """Attempt to load FPs from the cache file. Returns (X, keep_idx, fp_sel) or None."""
            try:
                data = np.load(self.fp_cache_path, allow_pickle=False)
                ck = data.get("cache_key", np.array([""]))[0]
                if ck == _cache_key and data["X"].shape == (_n_fp, self.fp_bits):
                    fp_sel_arr = data["fp_sel"]
                    _fp_sel_loaded = fp_sel_arr if fp_sel_arr.size > 0 else None
                    print(
                        f"\t\t\t[UMAP] Loaded FP cache from {self.fp_cache_path} "
                        f"({data['X'].shape[0]} molecules)."
                    )
                    return data["X"], data["keep_idx"].tolist(), _fp_sel_loaded
                else:
                    print("\t\t\t[UMAP] FP cache key mismatch — recomputing.")
            except Exception as e:
                print(f"\t\t\t[UMAP] FP cache not loaded ({e}) — recomputing.")
            return None

        def _compute_fps():
            """Compute FPs (with optional subsampling) and return (X, keep_idx, fp_sel)."""
            assert self._cached_train_smiles_full is not None
            if _n_fp < n_full:
                _rng_pre = np.random.RandomState(self.random_state)
                _fp_sel = _rng_pre.choice(n_full, size=_n_fp, replace=False)
                _work = [self._cached_train_smiles_full[i] for i in _fp_sel]
                print(
                    f"\t\t\t[TRAIN] Subsampling {_n_fp}/{n_full} molecules for landmark FP computation "
                    f"(landmark_presample={self.landmark_presample})."
                )
            else:
                _fp_sel = None
                _work = self._cached_train_smiles_full

            t0 = time.perf_counter()
            _X, _keep = self._compute_fingerprints_np(_work)
            if _X is None or _X.shape[0] == 0:
                raise RuntimeError("No valid fingerprints could be computed for training set.")
            skipped = len(_work) - _X.shape[0]
            print(
                f"\t\t\t[TRAIN] FPs computed: {_X.shape[0]} (skipped invalid: {skipped}) "
                f"in {time.perf_counter() - t0:.1f}s"
            )
            return _X, _keep, _fp_sel

        def _save_cache(X, keep, fp_sel):
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.fp_cache_path)), exist_ok=True)
                # tmp name must end with .npz — numpy appends .npz if it doesn't
                _tmp = self.fp_cache_path.rsplit(".npz", 1)[0] + ".tmp.npz"
                np.savez_compressed(
                    _tmp,
                    X=X,
                    keep_idx=np.array(keep, dtype=np.int32),
                    fp_sel=fp_sel if fp_sel is not None else np.array([], dtype=np.int32),
                    cache_key=np.array([_cache_key]),
                )
                os.replace(_tmp, self.fp_cache_path)  # atomic on Linux
                print(f"\t\t\t[UMAP] FP cache saved → {self.fp_cache_path}")
            except Exception as e:
                print(f"\t\t\t[UMAP] FP cache save failed ({e}); continuing without cache.")

        # --- Main flow ---
        _result = None
        if self.fp_cache_path:
            # Fast path: no lock needed if file already exists and matches
            _result = _try_load_cache()

        if _result is None:
            if self.fp_cache_path:
                # Slow path: acquire exclusive lock so only one pipeline computes FPs
                _lock_path = self.fp_cache_path + ".lock"
                os.makedirs(os.path.dirname(os.path.abspath(_lock_path)), exist_ok=True)
                with open(_lock_path, "w") as _lf:
                    print("\t\t\t[UMAP] Waiting for FP cache lock...")
                    fcntl.flock(_lf, fcntl.LOCK_EX)
                    print("\t\t\t[UMAP] FP cache lock acquired.")
                    # Double-check: winner may have written while we waited
                    _result = _try_load_cache()
                    if _result is None:
                        _X, _keep, _fp_sel = _compute_fps()
                        _save_cache(_X, _keep, _fp_sel)
                        _result = (_X, _keep, _fp_sel)
                    # lock released automatically when `with` block exits
            else:
                _X, _keep, _fp_sel = _compute_fps()
                _result = (_X, _keep, _fp_sel)

        X_full_bool, train_keep_idx, _fp_sel = _result
        _train_smiles_work = (
            [self._cached_train_smiles_full[i] for i in _fp_sel]
            if _fp_sel is not None
            else self._cached_train_smiles_full
        )

        if self.landmarkSize is not None:
            k = min(int(self.landmarkSize), X_full_bool.shape[0])
            print(f"\t\t\t[Landmarks] Target k={k} (config)")
        else:
            k = self._suggest_landmark_size(n_full)
            print(f"\t\t\t[Landmarks] Target k={k} (auto)")
        self._landmark_idx = self._select_landmarks(X_full_bool, k)
        self._X_landmarks = X_full_bool[self._landmark_idx]
        self._landmark_train_indices = np.asarray(
            [train_keep_idx[i] for i in self._landmark_idx], dtype=int
        )

        import umap  # type: ignore

        self._umap = umap.UMAP(
            n_neighbors=40,
            min_dist=0.1,
            metric="jaccard",
            # random_state omitted intentionally: setting it forces n_jobs=1,
            # making fit single-threaded. The numpy seed above ensures reproducible
            # neighbor selection; UMAP layout will vary slightly across runs.
            n_jobs=self.n_jobs,
            # With < 4096 landmarks UMAP sets _small_data=True, causing
            # transform() to use brute-force pairwise_distances (single-
            # threaded for jaccard). force_approximation_algorithm makes
            # it build a pynndescent search index instead, so transform()
            # uses the fast parallelized approximate NN query.
            force_approximation_algorithm=True,
            verbose=False,
        )
        t1 = time.perf_counter()
        assert self._X_landmarks is not None
        print(f"\t\t\t[UMAP] Fitting on {self._X_landmarks.shape[0]} landmarks...")
        self._Y_landmarks = np.asarray(self._umap.fit_transform(self._X_landmarks))
        assert self._Y_landmarks is not None
        print(f"\t\t\t[UMAP] Fit done in {time.perf_counter() - t1:.1f}s")

        assert self._X_landmarks is not None
        mask_land = np.isfinite(self._Y_landmarks).all(axis=1)
        if not mask_land.all():
            dropped = int((~mask_land).sum())
            print(f"\t\t\t[UMAP] WARNING: {dropped} landmark points had NaN/Inf; excluding.")
            assert self._Y_landmarks is not None
            self._Y_landmarks = self._Y_landmarks[mask_land]
            self._X_landmarks = self._X_landmarks[mask_land]
            if self._landmark_train_indices is not None:
                self._landmark_train_indices = self._landmark_train_indices[mask_land]

        # Subsample BEFORE transforming — UMAP transform with jaccard metric uses
        # brute-force pairwise distances that are O(n·k·d) and extremely slow for
        # large n.  bg_subsample (e.g. 30k) is more than enough for the background
        # scatter and 2D overlap metric on the 2-D UMAP plane.
        if self.bg_subsample > 0 and X_full_bool.shape[0] > self.bg_subsample:
            rng_bg = np.random.RandomState(self.random_state)
            _bg_idx = rng_bg.choice(X_full_bool.shape[0], size=self.bg_subsample, replace=False)
            X_to_project = X_full_bool[_bg_idx]
            _proj_label = f"{self.bg_subsample}/{X_full_bool.shape[0]}"
        else:
            X_to_project = X_full_bool
            _proj_label = str(X_full_bool.shape[0])
        print(f"\t\t\t[UMAP] Projecting TRAIN into stable frame ({_proj_label} molecules)...")
        t2 = time.perf_counter()
        if self.transform_chunk > 0 and X_to_project.shape[0] > self.transform_chunk:
            B = self.transform_chunk
            Y_list = []
            for s in range(0, X_to_project.shape[0], B):
                e = min(s + B, X_to_project.shape[0])
                Y_list.append(self._umap.transform(X_to_project[s:e]))
                print(f"\t\t\t  - projected {e}/{X_to_project.shape[0]}")
            self._Y_train_full = np.vstack(Y_list)
        else:
            result = self._umap.transform(X_to_project)
            self._Y_train_full = np.asarray(result)
        assert self._Y_train_full is not None
        print(f"\t\t\t[UMAP] BG projection in {time.perf_counter() - t2:.1f}s")

        mask_bg = np.isfinite(self._Y_train_full).all(axis=1)
        if not mask_bg.all():
            dropped = int((~mask_bg).sum())
            print(
                f"\t\t\t[UMAP] WARNING: {dropped} TRAIN points had NaN/Inf in 2D; excluding from kNN/plot."
            )
            self._Y_train_full = self._Y_train_full[mask_bg]

        t3 = time.perf_counter()
        landmark_smiles = [_train_smiles_work[i] for i in self._landmark_train_indices]
        self._train_rdkit_fps_landmarks = self._compute_fingerprints_rdkit(landmark_smiles)
        print(
            f"\t\t\t[Tanimoto] Landmark refs: {len(self._train_rdkit_fps_landmarks)} in {time.perf_counter() - t3:.1f}s"
        )

        if self.use_full_tanimoto:
            t4 = time.perf_counter()
            self._train_rdkit_fps_full = self._compute_fingerprints_rdkit(
                self._cached_train_smiles_full
            )
            print(
                f"\t\t\t[Tanimoto] FULL TRAIN refs: {len(self._train_rdkit_fps_full)} in {time.perf_counter() - t4:.1f}s"
            )

        if self.compute_train_percentiles and self._train_rdkit_fps_landmarks:
            print("\t\t\t[Percentiles] Computing TRAIN→TRAIN NN percentiles on landmarks…")
            nn_max = []
            fps = self._train_rdkit_fps_landmarks
            for i, fp in enumerate(fps):
                sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
                if sims:
                    sims[i] = -1.0
                    nn_max.append(max(sims))
                else:
                    nn_max.append(0.0)
                if (i + 1) % 1000 == 0:
                    print(f"\t\t\t  - processed {i + 1}/{len(fps)}")
            nn_max_arr = np.asarray(nn_max, dtype=np.float32)
            self._train_nn_percentiles = {
                90: float(np.percentile(nn_max_arr, 90)),
                95: float(np.percentile(nn_max_arr, 95)),
                99: float(np.percentile(nn_max_arr, 99)),
            }
            p = self._train_nn_percentiles
            print(f"\t\t\t[Percentiles] NN p90={p[90]:.3f}, p95={p[95]:.3f}, p99={p[99]:.3f}")
        else:
            print("\t\t\t[Percentiles] Skipped.")

        self._cache_initialized = True
        print(
            "\t\t\t[UMAP] Stable frame ready. Background: FULL TRAIN; Metric: Jaccard; Seeds fixed."
        )

    # ---------- metric API ----------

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
        return self._eval(currentEpoch, model, listMolecules, isFinalEpoch=isFinalEpoch)

    def _eval(
        self,
        currentEpoch: int,
        model: "Any",
        listMolecules: Optional[List[Any]] = None,
        isFinalEpoch: bool = False,
    ):
        if listMolecules is None:
            listMolecules = []
        self._initialize_training_cache(model, listMolecules)
        assert self._cached_train_smiles_full is not None
        assert self._umap is not None
        assert self._Y_landmarks is not None
        assert self._Y_train_full is not None

        print(f"\t\t\t[Epoch {currentEpoch}] Generating {self.sampleQuantity} molecules…")
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
        cleanedMOLS = [cleanGeneratedMol(m, model.notation) for m in generatedMOLS]
        genSMILES = model.notation.toSMILES(cleanedMOLS)

        X_gen_bool, gen_keep_idx = self._compute_fingerprints_np(genSMILES)
        if X_gen_bool is None or X_gen_bool.shape[0] < 10:
            return {"error": "Insufficient molecules for UMAP analysis"}
        valid_gen_smiles = [genSMILES[i] for i in gen_keep_idx]
        skipped = len(genSMILES) - X_gen_bool.shape[0]
        print(
            f"\t\t\t[Epoch {currentEpoch}] Valid generated FPs: {X_gen_bool.shape[0]}"
            + (f" (skipped {skipped} invalid)." if skipped > 0 else ".")
        )

        t0 = time.perf_counter()
        Y_gen: np.ndarray = np.asarray(self._umap.transform(X_gen_bool))
        print(
            f"\t\t\t[Epoch {currentEpoch}] UMAP transform of generated in {time.perf_counter() - t0:.2f}s."
        )

        mask_gen2d = np.isfinite(Y_gen).all(axis=1)
        if not mask_gen2d.all():
            dropped = int((~mask_gen2d).sum())
            print(
                f"\t\t\t[Epoch {currentEpoch}] WARNING: {dropped} generated had NaN/Inf 2D coords; dropping for 2D overlap/plot."
            )
        Y_gen_plot_full = Y_gen[mask_gen2d]

        Y_bg_full = self._Y_train_full if self._Y_train_full is not None else self._Y_landmarks
        if self.bg_subsample > 0 and Y_bg_full.shape[0] > self.bg_subsample and not isFinalEpoch:
            rng = np.random.RandomState(self.random_state)
            sel = rng.choice(Y_bg_full.shape[0], size=self.bg_subsample, replace=False)
            Y_bg_plot = Y_bg_full[sel]
            bg_label = "Training"
        else:
            Y_bg_plot = Y_bg_full
            bg_label = (
                "Training (full)" if self._Y_train_full is not None else "Training (landmarks)"
            )

        t1 = time.perf_counter()
        if Y_bg_full.shape[0] > 80_000:
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(Y_bg_full)
            min_d = nn.kneighbors(Y_gen_plot_full, return_distance=True)[0].ravel()
            method = "1-NN (kd_tree)"
        else:
            from scipy.spatial.distance import cdist

            min_d = (
                cdist(Y_gen_plot_full, Y_bg_full).min(axis=1)
                if len(Y_gen_plot_full)
                else np.array([])
            )
            method = "cdist"
        overlap2d_pct = float((min_d < 0.75).sum()) / float(max(1, len(min_d))) * 100.0
        print(
            f"\t\t\t[Epoch {currentEpoch}] 2D overlap ({method}) in {time.perf_counter() - t1:.2f}s → {overlap2d_pct:.1f}% within 0.75."
        )

        t2 = time.perf_counter()
        ref_fps = (
            self._train_rdkit_fps_full
            if (self.use_full_tanimoto and self._train_rdkit_fps_full)
            else self._train_rdkit_fps_landmarks
        )
        assert ref_fps is not None
        ref_mode = "FULL TRAIN" if ref_fps is self._train_rdkit_fps_full else "LANDMARKS"
        print(f"\t\t\t[Epoch {currentEpoch}] Tanimoto reference: {ref_mode} ({len(ref_fps)} refs).")

        nn_max_gen = []
        gen_rdkit_fps = self._compute_fingerprints_rdkit(valid_gen_smiles)
        for fp in gen_rdkit_fps:
            sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
            nn_max_gen.append(max(sims) if sims else 0.0)
        nn_max_gen_arr = np.asarray(nn_max_gen, dtype=np.float32)

        coverage_fixed = {
            t: float((nn_max_gen_arr >= t).mean() * 100.0) for t in self.tanimoto_thresholds
        }
        coverage_pct = None
        if self._train_nn_percentiles:
            coverage_pct = {
                f"≥NN_train_p{p}": float((nn_max_gen_arr >= tau).mean() * 100.0)
                for p, tau in self._train_nn_percentiles.items()
            }

        print(
            f"\t\t\t[Epoch {currentEpoch}] Tanimoto coverage (fixed): "
            + ", ".join([f"≥{t:.1f}={coverage_fixed[t]:.1f}%" for t in self.tanimoto_thresholds])
        )
        if coverage_pct:
            print(
                f"\t\t\t[Epoch {currentEpoch}] Tanimoto coverage (percentiles): "
                + ", ".join([f"{k}={v:.1f}%" for k, v in coverage_pct.items()])
            )
        print(f"\t\t\t[Epoch {currentEpoch}] Tanimoto computed in {time.perf_counter() - t2:.2f}s.")

        Y_gen_vis = Y_gen_plot_full
        if self.plot_gen_cap > 0 and Y_gen_plot_full.shape[0] > self.plot_gen_cap:
            try:
                from sklearn.cluster import MiniBatchKMeans

                mbk = MiniBatchKMeans(
                    n_clusters=self.plot_gen_cap,
                    batch_size=4096,
                    max_iter=100,
                    n_init="auto",
                    random_state=self.random_state,
                )
                labels = mbk.fit_predict(Y_gen_plot_full)
                C = mbk.cluster_centers_
                use_idx = []
                for c in range(C.shape[0]):
                    members = np.where(labels == c)[0]
                    if members.size == 0:
                        continue
                    dif = Y_gen_plot_full[members] - C[c]
                    use_idx.append(members[np.argmin((dif * dif).sum(axis=1))])
                Y_gen_vis = Y_gen_plot_full[np.asarray(use_idx, dtype=int)]
            except Exception as e:
                print(
                    f"\t\t\t[Epoch {currentEpoch}] Plot cap failed ({e}); plotting all generated."
                )
                Y_gen_vis = Y_gen_plot_full

            x_landmarks = self._X_landmarks
            assert x_landmarks is not None
            assert self._cached_train_smiles_full is not None

        stats_lines = [
            f"Generated (valid): {X_gen_bool.shape[0]}",
            f"Landmarks: {x_landmarks.shape[0]}",
            f"Full training: {len(self._cached_train_smiles_full)}",
            f"UMAP overlap: {overlap2d_pct:.1f}%",
            "Tanimoto NN "
            + ", ".join([f"≥{t:.1f}:{coverage_fixed[t]:.0f}%" for t in self.tanimoto_thresholds]),
        ]
        if coverage_pct:
            stats_lines.append(
                "Pct " + ", ".join([f"{k}:{v:.0f}%" for k, v in coverage_pct.items()])
            )
        stats_text = "\n".join(stats_lines)

        results_dir = model.config.get("resultsDir", ".")
        os.makedirs(results_dir, exist_ok=True)
        plot_path = os.path.join(results_dir, f"umap_epoch_{currentEpoch}.png")

        n_gen_valid2d = Y_gen_plot_full.shape[0]
        gen_label = f"Generated (valid): {n_gen_valid2d} of {self.sampleQuantity}"

        n_bg_plot = Y_bg_plot.shape[0]
        bg_label_fmt = f"{bg_label} (n={n_bg_plot})"

        print(f"\t\t\t[Epoch {currentEpoch}] Saving UMAP figure → {plot_path}")
        plot_umap_scatter(
            Y_bg_plot,
            Y_gen_vis,
            plot_path,
            currentEpoch,
            landmark_label=bg_label_fmt,
            gen_label=gen_label,
            stats_text=stats_text,
        )

        result = {
            "umap_plot_path": plot_path,
            "generated_count_valid_fp": int(X_gen_bool.shape[0]),
            "landmark_count": int(x_landmarks.shape[0]),
            "full_training_count": int(len(self._cached_train_smiles_full)),
            "epoch": int(currentEpoch),
            "overlap2d_percentage": float(overlap2d_pct),
            "coverage_fixed": coverage_fixed,
        }
        if coverage_pct:
            result["coverage_percentiles"] = coverage_pct
        if currentEpoch == 0 and self._landmark_train_indices is not None:
            result["landmark_indices"] = self._landmark_train_indices.tolist()

        print(f"\t\t\t[Epoch {currentEpoch}] UMAP analysis done.")
        return result

    def name(self):
        return "chemical_space_umap_stable"


def chemicalSpaceUMAPStableEvery10(**kwargs):
    """Paper-ready chemical space (UMAP, Jaccard) every 10 epochs"""
    return chemicalSpaceUMAPStable(epochTrigger=10, finalOnly=False, **kwargs)


def chemicalSpaceUMAPStableFinalOnly(**kwargs):
    return chemicalSpaceUMAPStable(finalOnly=True, **kwargs)
