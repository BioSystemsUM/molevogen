# MolEvoGen

**Molecular Evolution and Generation Toolkit**

A comprehensive Python toolkit combining deep learning and evolutionary algorithms for molecular generation, optimization, and design. MolEvoGen integrates state-of-the-art generative models with multi-objective evolutionary strategies to explore chemical space efficiently.

## 🔬 Features

### DeepMolGen - Deep Learning for Molecular Generation

- **Multiple molecular representations**: SMILES, SELFIES, DeepSMILES
- **Generative architectures**: VAE, AAE, Seq2Seq autoencoders
- **PyTorch 2.x backend** with CUDA support
- **Transfer learning** capabilities for domain adaptation
- **Molecular metrics**: Validity, uniqueness, novelty, diversity, Fréchet ChemNet Distance (FCD)

### MolEvo - Evolutionary Optimization

- **Multi-objective optimization** with NSGA-II, NSGA-III, SPEA2
- **Evolutionary strategies**
- **Hybrid approaches** combining generative models with evolutionary algorithms
- **Predictive models integration** for property-guided generation

## 📋 Requirements

- Python 3.11
- CUDA-capable GPU (recommended, with CUDA 12.1+ drivers)
- 8GB+ RAM (16GB+ recommended)

## 🚀 Installation

### Development Installation

**Note:** The included [`environment.yml`](environment.yml) is configured for development and will install the package in editable mode.

```bash
# Clone the repository
git clone https://github.com/BioSystemsUM/EvoMolGen
cd molevogen

# Create the conda environment (installs all dependencies + package in editable mode)
conda env create -f environment.yml

# Activate the environment
conda activate molevogen

# Verify installation
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import rdkit; print(f'RDKit: {rdkit.__version__}')"
python -c "from molevogen import deepmolgen, molevo; print('✓ MolEvoGen ready!')"
```

**What is editable mode?**

- Changes to source code are immediately available without reinstalling
- Perfect for development and contributing to the project
- Package is importable from anywhere: `from molevogen.deepmolgen import smUtils`

**GPU Support:** Ensure your NVIDIA drivers support CUDA 12.1+

```bash
nvidia-smi  # Check CUDA version
```

## 📁 Project Structure

```
molevogen/
├── src/molevogen/          # Main package
│   ├── deepmolgen/         # Deep learning models
│   └── molevo/             # Evolutionary algorithms
├── scripts/                # Executable scripts
│   ├── deepmolgen/         # Training & evaluation scripts
│   └── molevo/             # Optimization scripts
├── examples/               # Jupyter notebooks & tutorials
├── configs/                # Configuration files
│   ├── moses_configs/      # MOSES benchmark configs
│   └── tartarus_configs/   # Custom configs
├── data/                   # Datasets (not tracked in git)
├── tests/                  # Unit tests
└── environment.yml         # Conda environment specification
```

## 📊 Datasets

The project includes support for:

- **MOSES**: Molecular Sets (MOSES) benchmark
- **PubChem**: Large-scale chemical database subsets
- **Custom datasets**: DRD2, Tartarus, Sweeteners

_Note: Datasets are not included in the repository. Download instructions coming soon._

## 🧪 Examples

Check the [`examples/`](examples/) directory for Jupyter notebooks demonstrating:

- Training generative models
- Molecular property prediction
- Multi-objective optimization
- Transfer learning workflows

## 🧬 Molecular Representations

MolEvoGen supports multiple molecular string representations:

- **SMILES**: Simplified Molecular Input Line Entry System
- **SELFIES**: SELF-referencIng Embedded Strings (robust, guaranteed valid)
- **DeepSMILES**: SMILES variant optimized for deep learning

## 🛠️ Development

### Running Tests

```bash
pytest tests/deepmolgen/
pytest tests/molevo/
```

### Code Formatting

```bash
black src/
isort src/
pylint src/molevogen
```

## 📝 Configuration

Model configurations are stored in [`configs/`](configs/):

- `moses_configs/`: Pre-configured settings for MOSES benchmark
- `tartarus_configs/`: Domain-specific configurations

## 🤝 Contributing

This is currently a private research project. For collaborators:

1. Create a new branch for your feature
2. Make your changes
3. Run tests and ensure code quality
4. Submit a pull request

## 📄 License

[To be determined]

## 🙏 Acknowledgments

MolEvoGen builds upon several excellent libraries and research:

- **RDKit**: Cheminformatics toolkit
- **PyTorch**: Deep learning framework
- **SELFIES**: Robust molecular representation ([Krenn et al., 2020](https://arxiv.org/abs/1905.13741))
- **MOSES**: Molecular generation benchmark ([Polykovskiy et al., 2020](https://arxiv.org/abs/1811.12823))
- **JMetalPy**: Multi-objective optimization framework

**Note**: This project is under active development. API and structure may change.
