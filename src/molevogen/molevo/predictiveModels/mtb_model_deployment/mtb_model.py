"""
MTB Multitask Model - Deployment Version
Standalone model definition for deployment
"""

import os
import pandas as pd
import numpy as np
import subprocess
import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pathlib import Path
from typing import List, Dict, Union
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC

class MultitaskLitModule(pl.LightningModule):
    """Multitask Lightning Module for antimicrobial predictions"""
    
    def __init__(self, task_names, input_dim, hidden_dim=256, task_weights=None, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()

        self.task_names = task_names
        self.lr = lr

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Task-specific heads
        self.heads = nn.ModuleDict({
            task: nn.Linear(hidden_dim, 1) for task in task_names
        })

        # Loss weights
        self.task_weights = task_weights or {task: 1.0 for task in task_names}

        # Metrics
        self.metrics = nn.ModuleDict({
            task: nn.ModuleDict({
                'acc': BinaryAccuracy(),
                'auroc': BinaryAUROC()
            }) for task in task_names
        })

    def forward(self, x):
        shared = self.encoder(x)
        return {task: self.heads[task](shared).squeeze(-1) for task in self.task_names}

    def compute_loss(self, preds, labels):
        loss = 0
        for task in self.task_names:
            y = labels[task]
            mask = ~torch.isnan(y)
            if mask.sum() > 0:
                task_loss = F.binary_cross_entropy_with_logits(preds[task][mask], y[mask])
                loss += self.task_weights[task] * task_loss
        return loss

    def training_step(self, batch, batch_idx):
        x, labels = batch
        preds = self(x)
        loss = self.compute_loss(preds, labels)
        self.log("train_loss", loss)
        return loss

def unique_dir_name():
    """Generate unique directory name with timestamp"""
    return datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

def smiles_to_embeddings(smiles, gpu, kpgt_root, env_python, model_path, config="base"):
    """Convert SMILES to KPGT embeddings"""
    folder = unique_dir_name()
    datasets_dir = Path(kpgt_root) / "datasets"
    dataset_path = datasets_dir / folder
    dataset_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({"Class": [0] * len(smiles), "smiles": smiles})
    csv_path = dataset_path / f"{folder}.csv"
    df.to_csv(csv_path, index=False)

    # Change to KPGT script dir
    original_path = Path.cwd()
    script_dir = Path(kpgt_root) / "scripts"
    os.chdir(script_dir)

    try:
        # Run preprocessing
        subprocess.run([
            env_python,
            str(script_dir / "preprocess_downstream_dataset.py"),
            "--data_path", str(datasets_dir),
            "--dataset", folder
        ], check=True)

        # Run feature extraction
        subprocess.run([
            env_python,
            str(script_dir / "extract_features.py"),
            "--config", config,
            "--model_path", str(model_path),
            "--data_path", str(datasets_dir),
            "--gpu", str(gpu),
            "--dataset", folder
        ], check=True)

    finally:
        os.chdir(original_path)

    # Load embeddings
    npz_path = dataset_path / "kpgt_base.npz"
    data = np.load(npz_path)
    fps_array = data["fps"]

    # Cleanup
    import shutil
    shutil.rmtree(dataset_path)

    return fps_array

class SMILESPredictor:
    """Complete pipeline for SMILES → Predictions"""
    
    def __init__(self, 
                 checkpoint_path: str,
                 kpgt_root: str,
                 kpgt_env_python: str,
                 kpgt_model_path: str,
                 gpu: int = 0,
                 device: str = "auto"):
        """Initialize the predictor"""
        
        self.checkpoint_path = checkpoint_path
        self.kpgt_root = kpgt_root
        self.kpgt_env_python = kpgt_env_python
        self.kpgt_model_path = kpgt_model_path
        self.gpu = gpu
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Model configuration
        self.task_names = ['label_h37rv', 'label_resistant', 'label_mdr']
        self.input_dim = 2304  # KPGT embedding dimension
        
        # Load model
        self._load_model()
        
    def _load_model(self):
        """Load the trained multitask model"""
        print(f"📦 Loading model from: {self.checkpoint_path}")
        
        # Load checkpoint
        self.model = MultitaskLitModule.load_from_checkpoint(
            self.checkpoint_path,
            task_names=self.task_names,
            input_dim=self.input_dim
        )
        
        self.model.eval()
        self.model.to(self.device)
        print(f"✅ Model loaded on {self.device}")
    
    def predict_smiles(self, smiles: Union[str, List[str]]) -> Dict:
        """
        Predict antimicrobial activity for SMILES string(s)
        """
        # Ensure smiles is a list
        if isinstance(smiles, str):
            smiles = [smiles]
        
        print(f"🧬 Processing {len(smiles)} SMILES...")
        
        # Step 1: Convert SMILES to embeddings
        print("🔄 Converting SMILES to embeddings...")
        embeddings = smiles_to_embeddings(
            smiles=smiles,
            gpu=self.gpu,
            kpgt_root=self.kpgt_root,
            env_python=self.kpgt_env_python,
            model_path=self.kpgt_model_path
        )
        
        print(f"✅ Generated embeddings: {embeddings.shape}")
        
        # Step 2: Run inference
        print("🧠 Running multitask prediction...")
        
        # Convert to tensor
        x = torch.tensor(embeddings, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            # Get logits
            logits = self.model(x)
            
            # Convert to probabilities
            probs = {task: torch.sigmoid(logits[task]).cpu().numpy() 
                    for task in self.task_names}
        
        # Step 3: Format results
        results = {
            "smiles": smiles,
            "predictions": {}
        }
        
        for i, smi in enumerate(smiles):
            results["predictions"][smi] = {
                "H37Rv_inhibition": float(probs["label_h37rv"][i]),
                "resistance_inhibition": float(probs["label_resistant"][i]), 
                "MDR_inhibition": float(probs["label_mdr"][i])
            }
        
        # Summary statistics
        results["summary"] = {
            "total_molecules": len(smiles),
            "average_predictions": {
                "H37Rv_inhibition": float(np.mean(probs["label_h37rv"])),
                "resistance_inhibition": float(np.mean(probs["label_resistant"])),
                "MDR_inhibition": float(np.mean(probs["label_mdr"]))
            }
        }
        
        print("✅ Predictions completed!")
        return results