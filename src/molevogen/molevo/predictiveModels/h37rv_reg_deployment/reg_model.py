"""
H37Rv Regression Model - Deployment Version
Standalone model definition for deployment.

Predicts mic_log = -log10(MIC_uM) for M. tuberculosis H37Rv strain.
Higher mic_log → lower MIC (more potent). Threshold: mic_log > -1 (MIC < 10 μM) = active.
"""

import os
import datetime
import subprocess
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl  #pylint: disable=import-error
from pathlib import Path
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau


class MoleculeRegressor(pl.LightningModule):
    """
    DNN regression model predicting mic_log = -log10(MIC_uM).
    Architecture: 4-layer MLP with BatchNorm, GELU activations and dropout.
    Input: 2304-dim KPGT base embeddings.
    Output: scalar mic_log value.
    """

    def __init__(self, input_size=2304, output_size=1):
        super().__init__()
        self.save_hyperparameters()

        self.model = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(128, output_size),
        )

        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = {
            "scheduler": ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=3
            ),
            "monitor": "val_loss",
        }
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}

    def training_step(self, batch, batch_idx):
        x, y = batch
        if x.size(0) == 1:
            return None
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y.view(-1, 1))
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        if x.size(0) == 1:
            return None
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y.view(-1, 1))
        self.log("val_loss", loss)
        return loss


# ---------------------------------------------------------------------------
# KPGT embedding helper
# ---------------------------------------------------------------------------

def _unique_dir_name():
    return datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S-%f")


def smiles_to_embeddings(smiles, gpu, kpgt_root, env_python, model_path, config="base"):
    """Convert a list of SMILES strings to KPGT base embeddings.

    Returns (embeddings, valid_smiles) where valid_smiles is the subset of
    input SMILES that KPGT's RDKit could parse.  embeddings has shape
    (len(valid_smiles), 2304).
    """
    folder = _unique_dir_name()
    datasets_dir = Path(kpgt_root) / "datasets"
    dataset_path = datasets_dir / folder
    dataset_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({"Class": [0] * len(smiles), "smiles": smiles})
    csv_path = dataset_path / f"{folder}.csv"
    df.to_csv(csv_path, index=False)

    original_path = Path.cwd()
    script_dir = Path(kpgt_root) / "scripts"
    os.chdir(script_dir)

    # The parent process may restrict CUDA_VISIBLE_DEVICES (e.g. to a single
    # GPU for deepmolgen training).  KPGT subprocesses use the *physical* GPU
    # ordinal passed via --gpu, so we need to expose that device directly.
    sub_env = os.environ.copy()
    sub_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    kpgt_gpu = "0"  # always 0 inside the subprocess (only one GPU visible)

    try:
        # Pre-filter SMILES using KPGT's own RDKit to remove molecules that
        # are valid in our env but invalid in the (potentially older) KPGT env.
        # This prevents RDKFingerprint(NoneType) crashes in preprocess_downstream_dataset.py.
        filter_script = (
            "import pandas as pd; from rdkit import Chem; "
            f"df = pd.read_csv('{csv_path}'); "
            "mask = df['smiles'].apply(lambda s: Chem.MolFromSmiles(str(s)) is not None); "
            "n_bad = (~mask).sum(); "
            "print(f'KPGT pre-filter: {n_bad} invalid SMILES removed') if n_bad else None; "
            f"df[mask].to_csv('{csv_path}', index=False)"
        )
        subprocess.run(
            [env_python, "-c", filter_script],
            check=True, capture_output=True, text=True,
        )

        # Read back filtered CSV to know which SMILES survived
        df_filtered = pd.read_csv(csv_path)
        valid_smiles = df_filtered["smiles"].tolist()

        if not valid_smiles:
            shutil.rmtree(dataset_path, ignore_errors=True)
            return np.empty((0, 2304), dtype=np.float32), []

        subprocess.run(
            [
                env_python,
                str(script_dir / "preprocess_downstream_dataset.py"),
                "--data_path", str(datasets_dir),
                "--dataset", folder,
            ],
            check=True,
        )

        subprocess.run(
            [
                env_python,
                str(script_dir / "extract_features.py"),
                "--config", config,
                "--model_path", str(model_path),
                "--data_path", str(datasets_dir),
                "--gpu", kpgt_gpu,
                "--dataset", folder,
            ],
            check=True,
            env=sub_env,
        )
    finally:
        os.chdir(original_path)

    npz_path = dataset_path / "kpgt_base.npz"
    data = np.load(npz_path)
    fps_array = data["fps"]
    shutil.rmtree(dataset_path)
    return fps_array, valid_smiles


# ---------------------------------------------------------------------------
# High-level predictor
# ---------------------------------------------------------------------------

class SMILESRegressorPredictor:
    """
    Complete pipeline: SMILES → KPGT embeddings → MoleculeRegressor → mic_log predictions.

    Output per molecule:
      - mic_log  : predicted -log10(MIC_uM)
      - mic_uM   : inferred MIC in μM  (10 ** -mic_log)
      - active   : True if mic_log > MIC_LOG_THRESHOLD  (i.e., MIC < 10 μM)
    """

    MIC_LOG_THRESHOLD = -1.0  # equivalent to MIC < 10 μM

    def __init__(
        self,
        checkpoint_path,
        kpgt_root,
        kpgt_env_python,
        kpgt_model_path,
        gpu=0,
        device="auto",
    ):
        self.checkpoint_path = checkpoint_path
        self.kpgt_root = kpgt_root
        self.kpgt_env_python = kpgt_env_python
        self.kpgt_model_path = kpgt_model_path
        self.gpu = gpu

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._load_model()

    def _load_model(self):
        print(f"📦 Loading model from: {self.checkpoint_path}")
        self.model = MoleculeRegressor.load_from_checkpoint(
            self.checkpoint_path, map_location="cpu"
        )
        self.model.eval()
        self.model.to(self.device)
        print(f"✅ Model loaded on {self.device}")

    def predict_smiles(self, smiles):
        """
        Predict mic_log for one or more SMILES.

        Returns a dict:
          {
            "smiles": [...],
            "predictions": {
              "<smiles>": {"mic_log": float, "mic_uM": float, "active": bool},
              ...
            },
            "summary": { "total_molecules", "active_count",
                         "average_mic_log", "average_mic_uM" }
          }
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        # First pass: filter with our own RDKit
        from rdkit import Chem
        smiles = [s for s in smiles
                  if s and Chem.MolFromSmiles(s) is not None]

        if not smiles:
            print("❌ No valid SMILES to predict")
            return {
                "smiles": [],
                "predictions": {},
                "summary": {
                    "total_molecules": 0,
                    "active_count": 0,
                    "average_mic_log": 0.0,
                    "average_mic_uM": 0.0,
                },
            }

        print(f"🧬 Processing {len(smiles)} SMILES...")
        print("🔄 Converting SMILES to embeddings...")
        # smiles_to_embeddings also pre-filters with KPGT's RDKit and returns
        # only the surviving subset (handles cross-env RDKit version mismatches).
        embeddings, kpgt_valid_smiles = smiles_to_embeddings(
            smiles=smiles,
            gpu=self.gpu,
            kpgt_root=self.kpgt_root,
            env_python=self.kpgt_env_python,
            model_path=self.kpgt_model_path,
        )

        if embeddings.shape[0] == 0:
            print("❌ No SMILES survived KPGT preprocessing")
            return {
                "smiles": [],
                "predictions": {},
                "summary": {
                    "total_molecules": 0,
                    "active_count": 0,
                    "average_mic_log": 0.0,
                    "average_mic_uM": 0.0,
                },
            }

        if len(kpgt_valid_smiles) < len(smiles):
            print(f"⚠️  KPGT env filtered {len(smiles) - len(kpgt_valid_smiles)} SMILES "
                  f"(RDKit version mismatch)")

        print(f"✅ Generated embeddings: {embeddings.shape}")
        print("🧠 Running regression prediction...")

        x = torch.tensor(embeddings, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            mic_log_preds = self.model(x).cpu().numpy().flatten()

        mic_uM_preds = 10.0 ** (-mic_log_preds)

        # Build predictions keyed by the SMILES that survived both filters
        results = {"smiles": kpgt_valid_smiles, "predictions": {}}
        for i, smi in enumerate(kpgt_valid_smiles):
            results["predictions"][smi] = {
                "mic_log": float(mic_log_preds[i]),
                "mic_uM": float(mic_uM_preds[i]),
                "active": bool(mic_log_preds[i] > self.MIC_LOG_THRESHOLD),
            }

        results["summary"] = {
            "total_molecules": len(kpgt_valid_smiles),
            "active_count": int((mic_log_preds > self.MIC_LOG_THRESHOLD).sum()),
            "average_mic_log": float(np.mean(mic_log_preds)),
            "average_mic_uM": float(np.mean(mic_uM_preds)),
        }

        print("✅ Predictions completed!")
        return results
