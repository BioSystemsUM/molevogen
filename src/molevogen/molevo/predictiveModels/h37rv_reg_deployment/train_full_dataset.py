"""
Train MoleculeRegressor on the full H37Rv dataset (all 5×5 CV folds merged).
Saves the best checkpoint (by val_loss) to:
    h37rv_reg_deployment/checkpoints/best_model.ckpt
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from glob import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).parent.resolve()
REPO_ROOT   = SCRIPT_DIR.parent
FOLDS_DIR   = REPO_ROOT / "data" / "cv" / "raw_h37rv_nr" / "folds" / "h37rv"
EMBED_CACHE = FOLDS_DIR / "kpgt_embeddings_cache.pkl"
OUT_DIR     = SCRIPT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Add kpgt_dnn to path so we can import MoleculeRegressor
sys.path.insert(0, str(REPO_ROOT / "pipeline" / "5_h37rv_nr_raw" / "kpgt_dnn"))
from model import MoleculeRegressor

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MoleculeDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.X = torch.tensor(embeddings, dtype=torch.float32)
        self.y = torch.tensor(labels,     dtype=torch.float32)

    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("📂 Loading fold CSVs …")
fold_files = sorted(glob(str(FOLDS_DIR / "h37rv_rep*.csv")))
if not fold_files:
    raise FileNotFoundError(f"No fold CSVs found in {FOLDS_DIR}")

all_dfs = [pd.read_csv(f)[["smiles", "label"]] for f in fold_files]
full_df  = pd.concat(all_dfs).drop_duplicates("smiles").reset_index(drop=True)
print(f"   Unique molecules: {len(full_df)}")

print("📦 Loading KPGT embedding cache …")
with open(EMBED_CACHE, "rb") as f:
    embed_cache = pickle.load(f)

missing = [s for s in full_df["smiles"] if s not in embed_cache]
if missing:
    raise ValueError(f"{len(missing)} SMILES missing from embedding cache")

X = np.array([embed_cache[s] for s in full_df["smiles"]])
y = full_df["label"].values
print(f"   Embeddings shape: {X.shape}")

# ---------------------------------------------------------------------------
# Train / val split  (90 / 10, stratified by binned mic_log)
# ---------------------------------------------------------------------------
try:
    bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=bins
    )
except Exception as e:
    print(f"⚠️  Stratified split failed ({e}), using random split")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

print(f"   Train: {len(y_train)}  Val: {len(y_val)}")

# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------
num_workers = min(8, os.cpu_count() // 2)
train_loader = DataLoader(MoleculeDataset(X_train, y_train),
                          batch_size=32, shuffle=True, num_workers=num_workers)
val_loader   = DataLoader(MoleculeDataset(X_val,   y_val),
                          batch_size=32, shuffle=False, num_workers=num_workers)

# ---------------------------------------------------------------------------
# Model & callbacks
# ---------------------------------------------------------------------------
model = MoleculeRegressor(input_size=X.shape[1])

checkpoint_cb = ModelCheckpoint(
    monitor="val_loss",
    dirpath=str(OUT_DIR),
    filename="best_model",
    save_top_k=1,
    mode="min",
    save_weights_only=True,
)

early_stop_cb = EarlyStopping(monitor="val_loss", patience=10, mode="min")

# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
gpu_id = int(os.environ.get("GPU_ID", 6))
accelerator = "gpu" if torch.cuda.is_available() else "cpu"
devices     = [gpu_id] if accelerator == "gpu" else None

trainer = pl.Trainer(
    max_epochs=100,
    callbacks=[checkpoint_cb, early_stop_cb],
    accelerator=accelerator,
    devices=devices,
    logger=False,
    enable_progress_bar=True,
)

print(f"\n🚀 Training on {accelerator.upper()} (device {devices}) …")
trainer.fit(model, train_loader, val_loader)

best_path = checkpoint_cb.best_model_path
print(f"\n✅ Training complete!")
print(f"   Best val_loss : {checkpoint_cb.best_model_score:.6f}")
print(f"   Checkpoint    : {best_path}")
print(f"\n   Ready to use:")
print(f"   from h37rv_reg_deployment.reg_api import predict")
print(f"   predict('NNC(=O)c1ccncc1')")
