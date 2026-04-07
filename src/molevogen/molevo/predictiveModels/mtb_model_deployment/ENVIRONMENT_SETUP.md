# Environment Setup Instructions

This directory contains the environment files needed to run the MTB prediction models.

## 📋 Prerequisites

- [Anaconda](https://www.anaconda.com/products/distribution) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- CUDA-compatible GPU (recommended for KPGT embeddings)
- At least 8GB RAM
- 10GB+ free disk space

## 🚀 Quick Setup

### 1. Install PredInhib Environment (Required)

```bash
# Create the main prediction environment
conda env create -f predinhib_env.yml
conda activate predinhib

# Test installation
python -c "import torch; import rdkit; print('✅ PredInhib environment ready!')"
```

### 2. Install KPGT Environment (Optional - for custom embeddings)

**Note**: KPGT is only needed if you want to generate new molecular embeddings. The MTB API works with pre-computed embeddings.

```bash
# Create KPGT environment  
conda env create -f kpgt_env.yml
conda activate KPGT

# Clone KPGT repository
cd ~
git clone https://github.com/lihan97/KPGT.git

# Download pre-trained model
mkdir -p ~/KPGT/models/pretrained/base/
# Download base.pth from: https://figshare.com/s/d488f30c23946cf6898f?file=35369662
# Place it in ~/KPGT/models/pretrained/base/base.pth
```

## 🔧 Configuration

### Update Paths in config.py

```python
# Edit config.py with your paths:
PREDINHIB_ROOT = "/path/to/predinhib_mtb"
PREDINHIB_ENV_PYTHON = "/path/to/miniconda3/envs/predinhib/bin/python"

# Only if using KPGT:
KPGT_ROOT = "/path/to/KPGT"  
KPGT_ENV_PYTHON = "/path/to/miniconda3/envs/KPGT/bin/python"
KPGT_MODEL_PATH = "/path/to/KPGT/models/pretrained/base/base.pth"
```

## 🧪 Testing Installation

### Test PredInhib Environment

```bash
conda activate predinhib
cd /path/to/mtb_model_deployment
python -c "
from mtb_api import predict
result = predict('CCO')  # This may take 5-10 seconds
print(f'✅ MTB API working! H37Rv: {result[\"h37rv\"][0]:.3f}')
"
```

### Test KPGT Environment (if installed)

```bash
conda activate KPGT
cd ~/KPGT
python scripts/extract_features.py --help
```

## 📦 What Each Environment Contains

### PredInhib Environment
- **PyTorch Lightning 2.5.1**: Deep learning framework
- **RDKit 2024.9.6**: Chemical informatics
- **Transformers 4.51.0**: For molecular embeddings
- **Pandas, NumPy, SciPy**: Data processing
- **Jupyter**: Interactive notebooks
- **All dependencies** for running MTB predictions

### KPGT Environment  
- **PyTorch 1.13.1**: Core deep learning
- **DGL**: Graph neural networks
- **PyTorch Geometric**: Graph convolutions
- **RDKit**: Molecular processing
- **Dependencies** for generating molecular graph embeddings

## 🔍 Troubleshooting

### Common Issues

**Import Error**: `ModuleNotFoundError: No module named 'xxx'`
```bash
# Make sure you're in the right environment
conda activate predinhib  # or KPGT
conda list | grep <package-name>
```

**CUDA Issues**: `RuntimeError: CUDA out of memory`
```bash
# For KPGT, reduce batch size or use CPU
export CUDA_VISIBLE_DEVICES=""  # Force CPU usage
```

**Path Issues**: `FileNotFoundError: No such file or directory`
```bash
# Update paths in config.py
# Make sure all paths are absolute, not relative
```

### Getting Help

1. Check that environments are properly activated
2. Verify all paths in `config.py` are correct
3. Ensure model files are downloaded and in the right location
4. Test with simple molecules first (e.g., "CCO", "CC(=O)O")

## 💡 Performance Tips

- **Use GPU** for faster KPGT embedding generation
- **Pre-compute embeddings** for large datasets
- **Batch predictions** instead of single molecules
- **Monitor memory usage** with large molecule sets

## 📂 File Structure After Setup

```
mtb_model_deployment/
├── predinhib_env.yml          # Main environment (required)
├── kpgt_env.yml              # KPGT environment (optional)  
├── ENVIRONMENT_SETUP.md      # This file
├── mtb_api.py                # Main prediction API
├── config.py                 # Path configuration
└── ...

~/KPGT/                       # KPGT repository (if installed)
├── models/pretrained/base/base.pth
├── scripts/
└── ...
```