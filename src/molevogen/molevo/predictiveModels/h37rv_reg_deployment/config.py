# H37Rv Regression Model - Deployment Configuration
# Update these paths to match your target system.

# --- Environment paths ---
PREDINHIB_PYTHON = "~/miniconda3/envs/predinhib/bin/python"
KPGT_ROOT        = "~/predator/KPGT"
KPGT_ENV_PYTHON  = "~/miniconda3/envs/KPGT/bin/python"
KPGT_MODEL_PATH  = "~/predator/KPGT/models/pretrained/base/base.pth"

# --- Hardware ---
GPU    = 0      # GPU index for KPGT embedding extraction (use 0 for first GPU)
DEVICE = "cpu"  # Device for regression inference: "cpu", "cuda", or "auto"

# --- Model details ---
INPUT_DIM       = 2304                    # KPGT base model embedding dimension
MIC_LOG_THRESHOLD = -1.0                  # mic_log > threshold → active (MIC < 10 μM)
CHECKPOINT_FILE = "checkpoints/best_model.ckpt"  # relative to this directory
