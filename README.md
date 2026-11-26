# MolEvoGen

Molecular Evolution and Generation Toolkit: a Python toolkit that combines deep
generative models with multi-objective evolutionary algorithms for molecular
generation, optimization and design.

This branch holds two case studies built on the toolkit, described under
[Case studies on this branch](#case-studies-on-this-branch).

## Components

**DeepMolGen** covers the generative side: VAE, AAE and Seq2Seq
autoencoders over SMILES, SELFIES and DeepSMILES, on a PyTorch 2.x backend
with CUDA support, together with transfer learning onto a target domain and the
usual generative metrics of validity, uniqueness, novelty, diversity and
Fréchet ChemNet Distance.

**MolEvo** covers the evolutionary side: multi-objective optimization with
NSGA-II, NSGA-III and SPEA2, single-objective runs, and the integration of
predictive models as objectives, so that a trained generator can be steered
towards a measured property.

## Requirements

- Python 3.11
- A CUDA-capable GPU is recommended, with CUDA 12.1 or later drivers
- 8 GB of RAM, 16 GB or more recommended

## Installation

[`environment.yml`](environment.yml) installs the dependencies and the package
itself in editable mode, so changes to the source take effect without
reinstalling.

```bash
git clone https://github.com/BioSystemsUM/EvoMolGen
cd molevogen
conda env create -f environment.yml
conda activate molevogen
```

To verify the installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from molevogen import deepmolgen, molevo; print('ready')"
```

## Repository layout

```text
src/molevogen/
  deepmolgen/        generative models, training, metrics
  molevo/            evolutionary algorithms, case studies, predictive models
scripts/
  deepmolgen/        training and evaluation entry points
  molevo/            optimization entry points
configs/             run configurations, one directory per study
misc/                post-processing analyses and figures
tests/               unit tests
data/                datasets, not versioned
```

## Case studies on this branch

Two case studies live here. Both follow the same shape: a generator is
pre-trained on GuacaMol, optionally fine-tuned on the domain, and then driven
by an evolutionary algorithm against one or more objectives, after which the
results are analysed in a notebook.

### DRD3 docking

Single-objective optimization of a docking score against the dopamine D3
receptor, minimized through the TDC DRD3 oracle.

| Path | Contents |
| --- | --- |
| [`src/molevogen/molevo/caseStudies/drd3.py`](src/molevogen/molevo/caseStudies/drd3.py) | the case study, which builds the problem around a single docking objective and parses the finished runs |
| [`src/molevogen/molevo/optimization/evaluation/dockingTDC.py`](src/molevogen/molevo/optimization/evaluation/dockingTDC.py) | the objective itself, which scores a batch of SMILES through the TDC oracle |
| [`configs/molevo/drd3/`](configs/molevo/drd3/) | EA configurations, grouped by the number of molecules evaluated, plus a `newConfigs/` set varying crossover and mutation |
| [`misc/DRD3_post_processing_analysis/`](misc/DRD3_post_processing_analysis/) | loading, metrics and plotting for the finished runs; `m1_score/` scores the survivors through an external API |

A separate benchmark exists alongside this case study, evaluating generative
models against the TDC DRD3 docking benchmark on its own terms, with
physicochemical analysis and benchmark metrics of its own. It carries its own
conda environments, because the docking oracle and the generative stack have
conflicting dependencies, and it is not versioned here.

### Sweetener design

Multi-objective optimization of sweetness and molecular quality, with a
sweetness classifier trained for the purpose acting as one of the two
objectives.

| Path | Contents |
| --- | --- |
| [`src/molevogen/molevo/predictiveModels/sweet2026/`](src/molevogen/molevo/predictiveModels/sweet2026/) | the sweetness model: `build_dataset.py` curates the dataset, `sweet_model_pipeline.py` trains, `automl/` searches featurizer and model pairs with Optuna, and `sweetness_predictor.py` serves P(sweet) to everything else |
| [`configs/deepmolgen/sweet26/predictor/automl/parallel/`](configs/deepmolgen/sweet26/predictor/automl/parallel/) | the twelve AutoML runs, one per featurizer and model pair over morgan, maccs and atom_pair against logistic regression, random forest, SVC and XGBoost |
| [`configs/deepmolgen/sweet26/tfl/`](configs/deepmolgen/sweet26/tfl/) | transfer learning of the pre-trained VAE onto sweeteners, in SMILES and in SELFIES |
| [`configs/molevo/sweet26/`](configs/molevo/sweet26/) | the four EA configurations: the pre-trained generator and the fine-tuned one, each in both notations |
| [`src/molevogen/molevo/caseStudies/sweet26.py`](src/molevogen/molevo/caseStudies/sweet26.py) | the case study, defining the two objectives and the quality aggregate |
| [`misc/Sweetners_2026_Analysis/`](misc/Sweetners_2026_Analysis/) | the analyses and their figures: `automl/` compares the candidate models, `generative_analysis/` evaluates the EA runs, and `posthoc_analysis/` filters and ranks the generated molecules |

The dataset is curated from a merge of FooDB with gold-standard taste data.
`build_dataset.py` canonicalizes without stereochemistry, discards molecules
whose label is contradicted elsewhere in the sources, and keeps one record per
molecule. The selected model is a Morgan fingerprint with an SVC, chosen by
validation F1 under a similarity split, so that the test set is structurally
distinct from the training set rather than merely disjoint.

Two objectives are maximized: `probSweet`, the classifier's P(sweet), and
`MolQuality`, an aggregate of molecular weight range, large rings, chirality,
logP and non-toxicity.

## Data availability

The `data/` directory is not versioned, with one exception: the input of the
sweetness transfer-learning runs,
`data/sweetners26/sweet26_clean_positives.smi`, is small enough to include and
the transfer-learning configurations cannot run without it.

The sweetness dataset is archived on Zenodo:
[10.5281/zenodo.24564585](https://doi.org/10.5281/zenodo.24564585)

The archive holds `merged_foodb_gold_sweetnessv3.csv`, the merged source
dataset that `build_dataset.py` reads. Place it in `data/sweetners26/` and run
the script to reproduce the curated dataset, the discarded label conflicts and
the per-step record counts reported in the methods.

## License

BSD 2-Clause. See [LICENSE](LICENSE).

## Acknowledgments

This work builds on research involving Tiago Sousa and João Correia, under the
supervision of Vítor Pereira and Miguel Rocha, who continue to supervise this
research line:

- Sousa et al., 2021, *Generative Deep Learning for Targeted Compound Design*,
  Journal of Chemical Information and Modeling,
  [10.1021/acs.jcim.0c01496](https://doi.org/10.1021/acs.jcim.0c01496)
- Sousa et al., 2021, *Combining Multi-objective Evolutionary Algorithms with
  Deep Generative Models Towards Focused Molecular Design*,
  [10.1007/978-3-030-72699-7_6](https://doi.org/10.1007/978-3-030-72699-7_6)

The toolkit relies on RDKit, PyTorch, JMetalPy, SELFIES
([Krenn et al., 2020](https://arxiv.org/abs/1905.13741)) and the MOSES
benchmark ([Polykovskiy et al., 2020](https://arxiv.org/abs/1811.12823)).
