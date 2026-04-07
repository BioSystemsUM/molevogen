# MTB Model Deployment Configuration

# Environment Paths - UPDATE THESE FOR YOUR TARGET SYSTEM
PREDINHIB_PYTHON = "~/miniconda3/envs/predinhib/bin/python"
KPGT_ROOT = "~/KPGT"  
KPGT_ENV_PYTHON = "~/miniconda3/envs/KPGT/bin/python"
KPGT_MODEL_PATH = "~/KPGT/models/pretrained/base/base.pth"

# Model Configuration  
GPU = 6 # Use 0 for first GPU, -1 for CPU (note: KPGT may have issues with -1)
DEVICE = "cpu"  # "cpu", "cuda", or "auto"

# Model Details
MODEL_TASKS = ["label_h37rv", "label_resistant", "label_mdr"]
EMBEDDING_DIM = 2304  # KPGT base model embedding dimension
CHECKPOINT_FILE = "version_2/checkpoints/epoch=6-step=1449.ckpt"