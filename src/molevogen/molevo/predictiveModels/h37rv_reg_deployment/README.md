# H37Rv Regression Model Deployment

Standalone deployment package for the **KPGT-DNN regression model** trained on the H37Rv *M. tuberculosis* dataset.

The model predicts `mic_log = -log10(MIC_uM)` — a continuous measure of inhibitory potency. An optional activity label is derived using the threshold `mic_log > -1` (MIC < 10 μM).

---

## Package structure

```
h37rv_reg_deployment/
├── reg_model.py          # MoleculeRegressor class + KPGT embedding helper + SMILESRegressorPredictor
├── reg_api.py            # H37RvPredictor class + predict() convenience function
├── config.py             # Path configuration (edit for your system)
├── test_deployment.py    # Smoke tests
├── README.md             # This file
└── checkpoints/
    └── best_model.ckpt   # ← copy your chosen checkpoint here
```

---

## Prerequisites

| Conda environment | Purpose |
|---|---|
| `predinhib` | Runs model inference (PyTorch, PyTorch Lightning) |
| `KPGT`      | Generates molecular embeddings |

See `mtb_model_deployment/ENVIRONMENT_SETUP.md` for installation instructions.

---

## Setup

### 1. Copy your checkpoint

```bash
cp /path/to/your/best_model_tb_reg_<timestamp>.ckpt \
   h37rv_reg_deployment/checkpoints/best_model.ckpt
```

### 2. Edit `config.py` (if paths differ from defaults)

```python
PREDINHIB_PYTHON = "~/miniconda3/envs/predinhib/bin/python"
KPGT_ROOT        = "~/predator/KPGT"
KPGT_ENV_PYTHON  = "~/miniconda3/envs/KPGT/bin/python"
KPGT_MODEL_PATH  = "~/predator/KPGT/models/pretrained/base/base.pth"
GPU    = 0
DEVICE = "cpu"
```

---

## Quick start

### Function API (simplest)

```python
from h37rv_reg_deployment.reg_api import predict

# Single molecule
result = predict("NNC(=O)c1ccncc1")   # isoniazid
print(result["mic_log"][0])   # e.g. 1.23   → -log10(MIC_uM)
print(result["mic_uM"][0])    # e.g. 0.059  → MIC in μM
print(result["active"][0])    # True if MIC < 10 μM

# Batch
result = predict(["CCO", "CC(=O)O", "NNC(=O)c1ccncc1"])
mic_log_list = result["mic_log"]   # list of floats, one per molecule
mic_uM_list  = result["mic_uM"]
active_list  = result["active"]
```

### Class API (more control)

```python
from h37rv_reg_deployment.reg_api import H37RvPredictor

predictor = H37RvPredictor(
    checkpoint_path="h37rv_reg_deployment/checkpoints/best_model.ckpt",
    # All other paths are auto-detected from common locations.
    # Override if needed:
    # predinhib_python="~/miniconda3/envs/predinhib/bin/python",
    # kpgt_root="~/predator/KPGT",
    # kpgt_env_python="~/miniconda3/envs/KPGT/bin/python",
    # kpgt_model_path="~/predator/KPGT/models/pretrained/base/base.pth",
    # gpu=0,
    # device="cpu",
)

result = predictor.predict("NNC(=O)c1ccncc1")
flat   = predictor.predict_single_dict("NNC(=O)c1ccncc1")
# flat = {'mic_log': 1.23, 'mic_uM': 0.059, 'active': True}
```

---

## Output format

`predict()` always returns a dict with **parallel lists**, one entry per input SMILES:

| Key | Type | Description |
|---|---|---|
| `mic_log` | `list[float]` | Predicted −log₁₀(MIC / μM) |
| `mic_uM`  | `list[float]` | Inferred MIC in μM (= 10^(−mic_log)) |
| `active`  | `list[bool]`  | True if `mic_log > −1` (MIC < 10 μM) |

---

## Model details

| Property | Value |
|---|---|
| Architecture | 4-layer MLP (512 → 256 → 128 → 1) |
| Activation | GELU + BatchNorm + Dropout |
| Input | 2304-dim KPGT base embeddings |
| Loss | MSE on mic_log |
| Optimizer | Adam (lr=1e-3, wd=1e-4) + ReduceLROnPlateau |
| Training data | H37Rv *M. tuberculosis* compounds |
| Activity threshold | mic_log > −1 (MIC < 10 μM) |

---

## Running tests

```bash
cd /path/to/predinhib_mtb
python h37rv_reg_deployment/test_deployment.py
```
