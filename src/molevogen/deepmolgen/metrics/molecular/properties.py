from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..base import baseMetric
from ..utils import cleanGeneratedMol
from ...torcha.base_model import baseModel
from .utils import (
    js_divergence,
    calculate_mol_properties,
    generated_stats,
    dataset_stats,
)


class molecularPropertiesMetric(baseMetric):
    """
    Analyzes molecular properties with cached training set properties for efficiency.
    Uses the entire training set for accurate statistical comparison.
    """

    def __init__(self, sampleQuantity=1024, epochTrigger=5, finalOnly=False, **kwargs):
        super(molecularPropertiesMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly

        self._cached_train_smiles: Optional[List[str]] = None
        self._cached_train_properties: Optional[Dict[str, List[Any]]] = None
        self._training_stats: Optional[Dict[str, Any]] = None
        self._cache_initialized = False

    def _initialize_training_cache(self, model, listMolecules):
        if self._cache_initialized:
            return

        print("\t\t\tInitializing training set cache for molecular properties...")

        if hasattr(model, "listMOLStrain") and model.listMOLStrain is not None:
            full_training_mols = model.listMOLStrain
            print(f"\t\t\tProcessing {len(full_training_mols)} FULL training molecules...")
        else:
            full_training_mols = listMolecules
            print(f"\t\t\tWARNING: Using validation molecules: {len(full_training_mols)} molecules")

        self._cached_train_smiles = model.notation.toSMILES(full_training_mols)
        self._cached_train_properties = calculate_mol_properties(self._cached_train_smiles)
        self._training_stats = dataset_stats(self._cached_train_properties, "train")

        self._cache_initialized = True
        n_cached = len(self._cached_train_smiles) if self._cached_train_smiles else 0
        print(f"\t\t\tTraining cache initialized: {n_cached} molecules processed")

    def eval(
        self,
        currentEpoch: int,
        model: baseModel,
        listMolecules: Optional[List] = None,
        isFinalEpoch=False,
    ):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        elif not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        try:
            self._initialize_training_cache(model, listMolecules)

            generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
            cleanedMOLS = [cleanGeneratedMol(mol, model.notation) for mol in generatedMOLS]
            generatedSMILES = model.notation.toSMILES(cleanedMOLS)

            gen_props = calculate_mol_properties(generatedSMILES)
            train_props = self._cached_train_properties or {}

            props: Dict[str, Any] = {
                **generated_stats(gen_props),
                **(self._training_stats or {}),
                "mw_js_divergence": js_divergence(gen_props["mw"], train_props.get("mw", [])),
                "logp_js_divergence": js_divergence(gen_props["logp"], train_props.get("logp", [])),
                "qed_js_divergence": js_divergence(gen_props["qed"], train_props.get("qed", [])),
                "explanation": {
                    "purpose": "Track molecular properties during training to ensure chemical validity",
                    "molecular_weight": "Average molecular weight — should be ~150–500 Da for drug-like molecules",
                    "logp": "Lipophilicity (optimal: –0.4 to 5.6)",
                    "qed": "Quantitative Estimate of Drug-likeness (0–1, higher is more drug-like)",
                    "lipinski_violations": "% violating Lipinski Rule of 5 (ideally <20% for drug-like sets)",
                    "training_set_size": len(self._cached_train_smiles)
                    if self._cached_train_smiles
                    else 0,
                },
            }

            print(f"\t\t\tMolecular Properties Analysis (Epoch {currentEpoch}):")
            print(
                f"\t\t\t\tMW:       {props['generated_mw_mean']:.1f}±{props['generated_mw_std']:.1f} Da  (Train: {props['train_mw_mean']:.1f}±{props['train_mw_std']:.1f})"
            )
            print(
                f"\t\t\t\tLogP:     {props['generated_logp_mean']:.2f}±{props['generated_logp_std']:.2f}  (Train: {props['train_logp_mean']:.2f}±{props['train_logp_std']:.2f})"
            )
            print(
                f"\t\t\t\tQED:      {props['generated_qed_mean']:.3f}±{props['generated_qed_std']:.3f}  (Train: {props['train_qed_mean']:.3f}±{props['train_qed_std']:.3f})"
            )
            print(
                f"\t\t\t\tLipinski: {props['generated_lipinski_violations']:.1f}% violations  (Train: {props['train_lipinski_violations']:.1f}%)"
            )
            print(
                f"\t\t\t\tJS div:   MW={props['mw_js_divergence']:.3f}  LogP={props['logp_js_divergence']:.3f}  QED={props['qed_js_divergence']:.3f}  (0=identical)"
            )

            return props

        except Exception as e:
            print(f"\t\t\tMolecular properties analysis failed: {e}")
            return {"error": f"Molecular properties failed: {e}"}

    def name(self):
        return "molecular_properties"


def molecularPropertiesEvery5():
    """Molecular properties analysis every 5 epochs using full training set"""
    return molecularPropertiesMetric(epochTrigger=5, finalOnly=False)


def molecularPropertiesEvery10():
    """Molecular properties analysis every 10 epochs using full training set"""
    return molecularPropertiesMetric(epochTrigger=10, finalOnly=False)


def molecularPropertiesFinalOnly():
    """Molecular properties analysis only at final epoch using full training set"""
    return molecularPropertiesMetric(finalOnly=True)


class molecularPropertiesDualMetric(baseMetric):
    """
    Dual molecular properties analysis comparing generated molecules with both:
    1. Pre-training dataset (e.g., GuacaMol)
    2. Transfer learning dataset (e.g., MTB actives)
    """

    def __init__(self, sampleQuantity=1024, epochTrigger=5, finalOnly=False, **kwargs):
        super(molecularPropertiesDualMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly

        self._cached_pretraining_smiles: Optional[List[str]] = None
        self._cached_pretraining_properties: Optional[Dict[str, List[Any]]] = None
        self._pretraining_stats: Optional[Dict[str, Any]] = None

        self._cached_tfl_smiles: Optional[List[str]] = None
        self._cached_tfl_properties: Optional[Dict[str, List[Any]]] = None
        self._tfl_stats: Optional[Dict[str, Any]] = None

        self._cache_initialized = False

    def _initialize_dual_cache(self, model, listMolecules):
        if self._cache_initialized:
            return

        print("\t\t\tInitializing dual dataset cache for molecular properties...")

        if hasattr(model, "listMOLStrain") and model.listMOLStrain is not None:
            tfl_training_mols: list = list(model.listMOLStrain)  # type: ignore[arg-type]
            print(f"\t\t\tProcessing {len(tfl_training_mols)} TFL training molecules...")
        else:
            tfl_training_mols = listMolecules
            print(
                f"\t\t\tWARNING: Using validation molecules for TFL: {len(tfl_training_mols)} molecules"
            )

        self._cached_tfl_smiles = model.notation.toSMILES(tfl_training_mols)
        self._cached_tfl_properties = calculate_mol_properties(
            self._cached_tfl_smiles, include_sascore=True
        )
        self._tfl_stats = dataset_stats(self._cached_tfl_properties, "TFL")

        pretraining_path = model.config.get("pretraining_dataset_path", "")
        if pretraining_path:
            print(f"\t\t\tLoading pre-training dataset from: {pretraining_path}")
            try:
                with open(pretraining_path, "r", encoding="utf-8") as f:
                    pretraining_smiles = [line.strip() for line in f if line.strip()]
                print(f"\t\t\tProcessing {len(pretraining_smiles)} pre-training molecules...")
                self._cached_pretraining_smiles = pretraining_smiles
                self._cached_pretraining_properties = calculate_mol_properties(
                    pretraining_smiles, include_sascore=True
                )
                self._pretraining_stats = dataset_stats(
                    self._cached_pretraining_properties, "Pre-training"
                )
            except Exception as e:
                print(
                    f"\t\t\tWARNING: Could not load pre-training dataset from {pretraining_path}: {e}"
                )
                self._cached_pretraining_smiles = self._cached_tfl_smiles
                self._cached_pretraining_properties = self._cached_tfl_properties
                self._pretraining_stats = self._tfl_stats
        else:
            print(
                "\t\t\tWARNING: No pretraining_dataset_path in config — using TFL dataset for both comparisons"
            )
            self._cached_pretraining_smiles = self._cached_tfl_smiles
            self._cached_pretraining_properties = self._cached_tfl_properties
            self._pretraining_stats = self._tfl_stats

        self._cache_initialized = True
        print("\t\t\tDual cache initialization complete!")

    def _eval(self, currentEpoch: int, model, listMolecules: Optional[List] = None):
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
        cleanedMOLS = [cleanGeneratedMol(mol, model.notation) for mol in generatedMOLS]
        return self.__call__(currentEpoch, model, cleanedMOLS, listMolecules)

    def __call__(self, epoch, model, generatedMols, validMols=None, **kwargs):
        if self.finalOnly and epoch != -1:
            return None

        self._initialize_dual_cache(model, validMols if validMols is not None else [])

        smiles_generated = model.notation.toSMILES(generatedMols[: self.sampleQuantity])
        generated_props = calculate_mol_properties(smiles_generated, include_sascore=True)

        return {
            **generated_stats(generated_props),
            **(self._pretraining_stats or {}),
            **(self._tfl_stats or {}),
            "tfl_molecules_data": self._cached_tfl_properties,
            "generated_molecules_data": generated_props,
        }

    def name(self):
        return "molecular_properties_dual"


def molecularPropertiesDualEvery5():
    """Dual molecular properties analysis every 5 epochs"""
    return molecularPropertiesDualMetric(epochTrigger=5, finalOnly=False)


def molecularPropertiesDualEvery10():
    """Dual molecular properties analysis every 10 epochs"""
    return molecularPropertiesDualMetric(epochTrigger=10, finalOnly=False)


def molecularPropertiesDualFinalOnly():
    """Dual molecular properties analysis only at final epoch"""
    return molecularPropertiesDualMetric(finalOnly=True)
