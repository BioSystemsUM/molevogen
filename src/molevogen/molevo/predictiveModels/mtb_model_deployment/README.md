# MTB Antimicrobial Prediction Model - Deployment Package

This package provides a complete deployment solution for predicting antimicrobial activity against Mycobacterium tuberculosis using SMILES molecular representations.

## 📁 Package Contents

```
mtb_model_deployment/
├── mtb_api.py                # Main API for predictions
├── mtb_model.py              # Model definition and core functionality  
├── config.py                 # Configuration settings
├── predinhib_env.yml         # Conda environment (required)
├── kpgt_env.yml             # KPGT environment (optional)
├── install.sh               # Quick installation script
├── ENVIRONMENT_SETUP.md      # Environment installation guide
├── requirements.txt          # Package dependencies
├── README.md                # This file
└── version_2/               # Trained model checkpoint
    ├── checkpoints/
    │   └── epoch=6-step=1449.ckpt
    ├── hparams.yaml
    └── metrics.csv
```

## 🛠️ Environment Setup

**Automated Setup (Recommended):**
```bash
# Run the installation script
./install.sh
```

**Manual Setup:**
```bash
# Install required environment
conda env create -f predinhib_env.yml
conda activate predinhib
```

For detailed installation instructions including KPGT setup, see **[ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md)**

## �🚀 Quick Start

### 1. Basic Usage

```python
from mtb_api import predict

# Single molecule prediction
result = predict("CCO")  # ethanol
print(f"H37Rv: {result['h37rv'][0]:.3f}, Resistant: {result['resistant'][0]:.3f}, MDR: {result['mdr'][0]:.3f}")

# Batch prediction  
smiles_list = ["CCO", "CC(=O)O", "c1ccccc1"]
batch_results = predict(smiles_list)

for i, smiles in enumerate(smiles_list):
    print(f"{smiles}: H37Rv={h37rv_list[i]:.3f}")
```

### 2. Object-Oriented API

```python
from mtb_api import MTBPredictor

# Initialize predictor
predictor = MTBPredictor(deployment_dir="/path/to/mtb_model_deployment")

# Make predictions
result = predictor.predict("CCO")
print(f"Single: H37Rv={result['h37rv'][0]:.3f}")

# Or use convenience method for single molecules
single_result = predictor.predict_single_dict("CCO")
print(f"Flat dict: H37Rv={single_result['h37rv']:.3f}")

# Batch predictions
batch_results = predictor.predict(["CCO", "CC(=O)O"])
```

### 3. Using from Different Directory (Recommended)

If your script is **not** in the same directory as `mtb_model_deployment`, use this approach:

```python
import sys
import os

# Add MTB deployment package to path
sys.path.append('/path/to/mtb_model_deployment')

# Now import normally
from mtb_api import MTBPredictor

# Use it
predictor = MTBPredictor()
result = predictor.predict("CCO")
print(f"H37Rv: {result['h37rv'][0]:.3f}")
```

#### Complete Example Script

```python
#!/usr/bin/env python3
"""
Molecular prediction analysis script
Works from any directory!
"""
import sys
import os
import pandas as pd

# Add MTB deployment package to path
MTB_DEPLOYMENT_PATH = "/home/malves/predinhib_mtb/mtb_model_deployment"
sys.path.append(MTB_DEPLOYMENT_PATH)

# Import the predictor
from mtb_api import MTBPredictor

def main():
    # Initialize predictor
    print("🚀 Initializing MTB Predictor...")
    predictor = MTBPredictor()
    
    # Test molecules
    test_molecules = [
        "CCO",                    # Ethanol
        "NNC(=O)c1ccncc1",       # Isoniazid  
        "CC(=O)O",               # Acetic acid
    ]
    
    print(f"🧬 Testing {len(test_molecules)} molecules...")
    
    # Single predictions with convenience method
    for smiles in test_molecules:
        result = predictor.predict_single_dict(smiles)
        print(f"{smiles:20}: H37Rv={result['h37rv']:.3f}, Resistant={result['resistant']:.3f}, MDR={result['mdr']:.3f}")
    
    # Batch prediction
    print("\\n📊 Batch prediction:")
    batch_results = predictor.predict(test_molecules)
    
    # Create results DataFrame
    results_df = pd.DataFrame({
        'SMILES': test_molecules,
        'H37Rv_probability': batch_results['h37rv'],
        'Resistant_probability': batch_results['resistant'],
        'MDR_probability': batch_results['mdr']
    })
    
    print(results_df)
    
    # Save results
    results_df.to_csv('mtb_predictions.csv', index=False)
    print("✅ Results saved to mtb_predictions.csv")

if __name__ == "__main__":
    main()
```

#### Robust Path Setup (Advanced)

For maximum reliability, use this approach that tries multiple paths:

```python
import sys
import os

def setup_mtb_api():
    """Setup MTB API with automatic path detection"""
    mtb_paths = [
        "/home/malves/predinhib_mtb/mtb_model_deployment",  # Absolute path
        "~/mtb_model_deployment",                           # Home directory
        "../mtb_model_deployment",                          # Relative path
        "./mtb_model_deployment",                          # Current directory
        os.environ.get('MTB_DEPLOYMENT_PATH', '')          # Environment variable
    ]
    
    for path in mtb_paths:
        expanded_path = os.path.expanduser(path)
        if os.path.exists(expanded_path):
            sys.path.append(expanded_path)
            try:
                from mtb_api import MTBPredictor
                print(f"✅ MTB API loaded from: {expanded_path}")
                return MTBPredictor
            except ImportError:
                continue
    
    raise ImportError("❌ Could not find MTB deployment package!")

# Use it
MTBPredictor = setup_mtb_api()
predictor = MTBPredictor()
```

#### Environment Variable Approach

Set an environment variable for even more flexibility:

```bash
# Add to your ~/.bashrc or script
export MTB_DEPLOYMENT_PATH="/path/to/mtb_model_deployment"
```

```python
import sys
import os

# Use environment variable
mtb_path = os.environ.get('MTB_DEPLOYMENT_PATH', '/default/path/to/mtb_model_deployment')
sys.path.append(mtb_path)

from mtb_api import MTBPredictor
```

## ⚙️ Setup Requirements

### 1. Environment Setup

You need **two separate conda environments**:

#### A. Predinhib Environment (for PyTorch Lightning)
```bash
conda create -n predinhib python=3.10
conda activate predinhib
pip install pytorch-lightning torch torchmetrics pandas numpy rdkit
```

#### B. KPGT Environment (for molecular embeddings)
```bash
conda create -n KPGT python=3.8
conda activate KPGT
# Install DGL and KPGT dependencies (see KPGT documentation)
pip install dgl torch rdkit numpy pandas scikit-learn
```

### 2. KPGT Installation

Install the KPGT framework separately:
```bash
git clone https://github.com/lihan97/KPGT.git ~/predator/KPGT
# Follow KPGT setup instructions
```

### 3. Update Configuration

Edit `config.py` with your system paths:
```python
PREDINHIB_PYTHON = "/home/user/miniconda3/envs/predinhib/bin/python"
KPGT_ROOT = "/home/user/predator/KPGT"  
KPGT_ENV_PYTHON = "/home/user/miniconda3/envs/KPGT/bin/python"
KPGT_MODEL_PATH = "/home/user/predator/KPGT/models/pretrained/base/base.pth"
```

## 📊 Model Output

The model predicts three antimicrobial activities:

- **H37Rv inhibition**: Activity against standard M. tuberculosis strain
- **Resistance inhibition**: Activity against drug-resistant strains  
- **MDR inhibition**: Activity against multi-drug resistant strains

Each prediction is a probability score between 0 and 1 (higher = more likely to be active).

## 🔧 Troubleshooting

### Common Issues

1. **Environment Setup**
   - See **[ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md)** for complete installation guide
   - Make sure you've activated the predinhib environment: `conda activate predinhib`

2. **"Could not find predinhib environment"**
   - Update `PREDINHIB_PYTHON` path in `config.py`
   - Install environment: `conda env create -f predinhib_env.yml`

3. **"Could not find KPGT installation"**  
   - Update `KPGT_ROOT` path in `config.py`
   - Install KPGT framework: see ENVIRONMENT_SETUP.md

3. **"Checkpoint not found"**
   - Ensure `version_2/checkpoints/epoch=6-step=1449.ckpt` exists
   - Check deployment directory structure

### GPU Issues

- If you get GPU errors, set `DEVICE = "cpu"` in `config.py`
- KPGT may have issues with `GPU = -1`, try `GPU = 0` even for CPU

## 📈 Performance

- **Single prediction**: ~5-10 seconds (includes KPGT embedding generation)
- **Batch prediction**: More efficient for multiple molecules
- **Memory**: ~2GB RAM, works on CPU or GPU

## 🎯 Example Results

```
CCO (ethanol):        H37Rv=0.043, Resistant=0.000, MDR=0.000  
CC(=O)O (acetic acid): H37Rv=0.084, Resistant=0.001, MDR=0.042
c1ccccc1 (benzene):   H37Rv=0.008, Resistant=0.000, MDR=0.001
```

## 📝 Notes

- **Cross-environment**: Runs from any Python environment, automatically calls predinhib and KPGT environments
- **Order preservation**: Batch predictions maintain input order
- **Error handling**: Clear error messages for common issues
- **Cleanup**: Automatically cleans temporary files

## 🤝 Support

For issues with:
- **Model predictions**: Check this README and config.py
- **KPGT setup**: See KPGT documentation  
- **Environment issues**: Verify conda environments and paths

## 📜 License

This deployment package is part of the PredInhib-MTB project.