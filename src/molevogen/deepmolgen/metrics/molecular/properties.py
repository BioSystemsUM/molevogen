from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED

from ..base import baseMetric
from ..utils import cleanGeneratedMol
from ...torcha.base_model import baseModel


class molecularPropertiesMetric(baseMetric):
    """
    Analyzes molecular properties with cached training set properties for efficiency.
    Uses the entire training set for accurate statistical comparison.
    """

    def __init__(self, sampleQuantity=1024, epochTrigger=5, finalOnly=False, **kwargs):
        super(molecularPropertiesMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly

        self._cached_train_smiles = None
        self._cached_train_properties = None
        self._training_stats = None
        self._cache_initialized = False

    def _initialize_training_cache(self, model, listMolecules):
        if self._cache_initialized:
            return

        print("\t\t\tInitializing training set cache for molecular properties...")

        if hasattr(model, 'listMOLStrain') and model.listMOLStrain is not None:
            full_training_mols = model.listMOLStrain
            print(
                f"\t\t\tProcessing {len(full_training_mols)} FULL training molecules...")
        else:
            full_training_mols = listMolecules
            print(
                f"\t\t\tWARNING: Using validation molecules: {len(full_training_mols)} molecules")

        self._cached_train_smiles = model.notation.toSMILES(full_training_mols)
        self._cached_train_properties = self._calculate_properties_optimized(
            self._cached_train_smiles)

        self._training_stats = {
            'train_mw_mean': np.mean(self._cached_train_properties['mw']) if self._cached_train_properties['mw'] else 0,
            'train_mw_std': np.std(self._cached_train_properties['mw']) if self._cached_train_properties['mw'] else 0,
            'train_logp_mean': np.mean(self._cached_train_properties['logp']) if self._cached_train_properties['logp'] else 0,
            'train_logp_std': np.std(self._cached_train_properties['logp']) if self._cached_train_properties['logp'] else 0,
            'train_qed_mean': np.mean(self._cached_train_properties['qed']) if self._cached_train_properties['qed'] else 0,
            'train_qed_std': np.std(self._cached_train_properties['qed']) if self._cached_train_properties['qed'] else 0,
            'train_lipinski_violations': np.mean(self._cached_train_properties['lipinski_violations']) * 100 if self._cached_train_properties['lipinski_violations'] else 0,
        }

        self._cache_initialized = True
        print(
            f"\t\t\tTraining cache initialized: {len(self._cached_train_smiles)} molecules processed")

    def eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None, isFinalEpoch=False):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        elif not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        else:
            return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        try:
            self._initialize_training_cache(model, listMolecules)

            generatedMOLS = model.generateMols(
                self.sampleQuantity, outFile=None)

            cleanedMOLS = []
            for mol in generatedMOLS:
                cleanedMol = cleanGeneratedMol(mol, model.notation)
                cleanedMOLS.append(cleanedMol)

            generatedSMILES = model.notation.toSMILES(cleanedMOLS)

            gen_props = self._calculate_properties_optimized(generatedSMILES)

            props = self._combine_properties(gen_props, self._training_stats)

            # Jensen-Shannon divergence of property distributions vs training
            props['mw_js_divergence'] = self._js_divergence(
                gen_props['mw'], self._cached_train_properties['mw'])
            props['logp_js_divergence'] = self._js_divergence(
                gen_props['logp'], self._cached_train_properties['logp'])
            props['qed_js_divergence'] = self._js_divergence(
                gen_props['qed'], self._cached_train_properties['qed'])

            props['explanation'] = {
                'purpose': 'Track molecular properties during training to ensure chemical validity',
                'molecular_weight': 'Average molecular weight - should be reasonable for drug-like molecules (~150-500 Da)',
                'logp': 'Lipophilicity measure - balance between water/fat solubility (optimal: -0.4 to 5.6)',
                'qed': 'Quantitative Estimate of Drug-likeness (0-1, higher is more drug-like)',
                'lipinski_violations': 'Percentage violating Lipinski Rule of 5 (should be <20% for drug-like sets)',
                'training_set_size': len(self._cached_train_smiles) if self._cached_train_smiles is not None else 0
            }

            print(
                f"\t\t\tMolecular Properties Analysis (Epoch {currentEpoch}):")
            print(
                f"\t\t\t\tMW: {props['generated_mw_mean']:.1f}±{props['generated_mw_std']:.1f} Da (Train: {props['train_mw_mean']:.1f}±{props['train_mw_std']:.1f})")
            print(
                f"\t\t\t\tLogP: {props['generated_logp_mean']:.2f}±{props['generated_logp_std']:.2f} (Train: {props['train_logp_mean']:.2f}±{props['train_logp_std']:.2f})")
            print(
                f"\t\t\t\tQED: {props['generated_qed_mean']:.3f}±{props['generated_qed_std']:.3f} (Train: {props['train_qed_mean']:.3f}±{props['train_qed_std']:.3f})")
            print(
                f"\t\t\t\tLipinski: {props['generated_lipinski_violations']:.1f}% violations (Train: {props['train_lipinski_violations']:.1f}%)")
            print(
                f"\t\t\t\tJS divergence: MW={props['mw_js_divergence']:.3f}, LogP={props['logp_js_divergence']:.3f}, QED={props['qed_js_divergence']:.3f} (0=identical, higher=more different)")

            return props

        except Exception as e:
            print(f"\t\t\tMolecular properties analysis failed: {str(e)}")
            return {"error": f"Molecular properties failed: {str(e)}"}

    def _calculate_properties_optimized(self, smiles_list):
        props = {'mw': [], 'logp': [], 'qed': [], 'lipinski_violations': []}
        n = len(smiles_list)
        print_every = max(1, n // 10) if n >= 10_000 else 0

        for idx, smi in enumerate(smiles_list):
            if print_every and (idx + 1) % print_every == 0:
                print(f"\t\t\t  properties: {idx + 1}/{n} ({100*(idx+1)//n}%)", end="\r")
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    mw = Descriptors.MolWt(mol)
                    logp = Crippen.MolLogP(mol)
                    qed = QED.qed(mol)

                    props['mw'].append(mw)
                    props['logp'].append(logp)
                    props['qed'].append(qed)

                    violations = sum([
                        mw > 500,
                        logp > 5,
                        Descriptors.NumHDonors(mol) > 5,
                        Descriptors.NumHAcceptors(mol) > 10
                    ])
                    props['lipinski_violations'].append(violations > 0)
            except Exception:
                continue

        return props

    def _js_divergence(self, p_vals, q_vals, n_bins: int = 50) -> float:
        """Jensen-Shannon divergence (symmetric, ≥0) between two property distributions.
        Small values mean similar distributions; large values mean divergent distributions."""
        if not p_vals or not q_vals:
            return 0.0
        all_vals = list(p_vals) + list(q_vals)
        lo, hi = min(all_vals), max(all_vals)
        if lo == hi:
            return 0.0
        p_hist, _ = np.histogram(p_vals, bins=n_bins, range=(lo, hi))
        q_hist, _ = np.histogram(q_vals, bins=n_bins, range=(lo, hi))
        eps = 1e-10
        p = (p_hist + eps).astype(float); p /= p.sum()
        q = (q_hist + eps).astype(float); q /= q.sum()
        m = 0.5 * (p + q)
        return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))

    def _combine_properties(self, gen_props, train_stats):
        return {
            'generated_mw_mean': np.mean(gen_props['mw']) if gen_props['mw'] else 0,
            'generated_mw_std': np.std(gen_props['mw']) if gen_props['mw'] else 0,
            'generated_logp_mean': np.mean(gen_props['logp']) if gen_props['logp'] else 0,
            'generated_logp_std': np.std(gen_props['logp']) if gen_props['logp'] else 0,
            'generated_qed_mean': np.mean(gen_props['qed']) if gen_props['qed'] else 0,
            'generated_qed_std': np.std(gen_props['qed']) if gen_props['qed'] else 0,
            'generated_lipinski_violations': np.mean(gen_props['lipinski_violations']) * 100 if gen_props['lipinski_violations'] else 0,
            **train_stats
        }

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
        super(molecularPropertiesDualMetric, self).__init__(
            epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly

        self._cached_pretraining_smiles = None
        self._cached_pretraining_properties = None
        self._pretraining_stats = None

        self._cached_tfl_smiles = None
        self._cached_tfl_properties = None
        self._tfl_stats = None

        self._cache_initialized = False

    def _initialize_dual_cache(self, model, listMolecules):
        if self._cache_initialized:
            return

        print("\t\t\tInitializing dual dataset cache for molecular properties...")

        if hasattr(model, 'listMOLStrain') and model.listMOLStrain is not None:
            tfl_training_mols: list = list(
                model.listMOLStrain)  # type: ignore[arg-type]
            print(
                f"\t\t\tProcessing {len(tfl_training_mols)} TFL training molecules...")
        else:
            tfl_training_mols = listMolecules
            print(
                f"\t\t\tWARNING: Using validation molecules for TFL: {len(tfl_training_mols)} molecules")

        self._cached_tfl_smiles = model.notation.toSMILES(tfl_training_mols)
        self._cached_tfl_properties = self._calculate_properties_optimized(
            self._cached_tfl_smiles)
        self._tfl_stats = self._compute_statistics(
            self._cached_tfl_properties, "TFL")

        if 'pretraining_dataset_path' in model.config and model.config['pretraining_dataset_path']:
            pretraining_path = model.config['pretraining_dataset_path']
            print(
                f"\t\t\tLoading pre-training dataset from: {pretraining_path}")

            try:
                with open(pretraining_path, 'r', encoding='utf-8') as f:
                    pretraining_smiles = [line.strip()
                                          for line in f.readlines() if line.strip()]

                print(
                    f"\t\t\tProcessing {len(pretraining_smiles)} pre-training molecules...")
                self._cached_pretraining_smiles = pretraining_smiles
                self._cached_pretraining_properties = self._calculate_properties_optimized(
                    pretraining_smiles)
                self._pretraining_stats = self._compute_statistics(
                    self._cached_pretraining_properties, "Pre-training")

            except Exception as e:
                print(
                    f"\t\t\tWARNING: Could not load pre-training dataset from {pretraining_path}: {e}")
                self._cached_pretraining_smiles = self._cached_tfl_smiles
                self._cached_pretraining_properties = self._cached_tfl_properties
                self._pretraining_stats = self._tfl_stats
        else:
            print("\t\t\tWARNING: No pretraining_dataset_path specified in config, using TFL dataset for both comparisons")
            self._cached_pretraining_smiles = self._cached_tfl_smiles
            self._cached_pretraining_properties = self._cached_tfl_properties
            self._pretraining_stats = self._tfl_stats

        self._cache_initialized = True
        print("\t\t\tDual cache initialization complete!")

    def _calculate_properties_optimized(self, smiles_list):
        props: Dict[str, List[Any]] = {
            'mw': [],
            'logp': [],
            'qed': [],
            'sascore': [],
            'lipinski_violations': []
        }

        try:
            # type: ignore[import]
            from molevogen.molevo.optimization import sascorer
            sascore_available = True
        except ImportError:
            print("SAScore not available - skipping SAScore calculation")
            sascore_available = False

        total_molecules = len(smiles_list)
        print(
            f"\t\t\tCalculating molecular properties for {total_molecules:,} molecules...")

        for i, smiles in enumerate(smiles_list):
            if (i + 1) % 50000 == 0:
                progress = (i + 1) / total_molecules * 100
                print(
                    f"\t\t\t  Progress: {i+1:,}/{total_molecules:,} molecules ({progress:.1f}%)", flush=True)

            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    mw = Descriptors.MolWt(mol)
                    logp = Descriptors.MolLogP(mol)
                    props['mw'].append(mw)
                    props['logp'].append(logp)
                    props['qed'].append(QED.qed(mol))

                    if sascore_available:
                        try:
                            props['sascore'].append(sascorer.calculateScore(mol))
                        except Exception:
                            pass  # skip; a missing entry is better than biasing stats with 0.0

                    violations = sum([
                        mw > 500,
                        logp > 5,
                        Descriptors.NumHDonors(mol) > 5,
                        Descriptors.NumHAcceptors(mol) > 10
                    ])
                    props['lipinski_violations'].append(violations > 0)
            except Exception:
                continue

        print(
            f"\t\t\tCompleted molecular property calculation for {len(props['mw']):,} valid molecules")
        return props

    def _compute_statistics(self, properties, dataset_name):
        return {
            f'{dataset_name.lower()}_mw_mean': np.mean(properties['mw']) if properties['mw'] else 0,
            f'{dataset_name.lower()}_mw_std': np.std(properties['mw']) if properties['mw'] else 0,
            f'{dataset_name.lower()}_logp_mean': np.mean(properties['logp']) if properties['logp'] else 0,
            f'{dataset_name.lower()}_logp_std': np.std(properties['logp']) if properties['logp'] else 0,
            f'{dataset_name.lower()}_qed_mean': np.mean(properties['qed']) if properties['qed'] else 0,
            f'{dataset_name.lower()}_qed_std': np.std(properties['qed']) if properties['qed'] else 0,
            f'{dataset_name.lower()}_sascore_mean': np.mean(properties['sascore']) if properties['sascore'] else 0,
            f'{dataset_name.lower()}_sascore_std': np.std(properties['sascore']) if properties['sascore'] else 0,
            f'{dataset_name.lower()}_lipinski_violations': np.mean(properties['lipinski_violations']) * 100 if properties['lipinski_violations'] else 0,
        }

    def _eval(self, currentEpoch: int, model, listMolecules: Optional[List] = None):
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)

        cleanedMOLS = []
        for mol in generatedMOLS:
            cleanedMOLS.append(cleanGeneratedMol(mol, model.notation))

        return self.__call__(currentEpoch, model, cleanedMOLS, listMolecules)

    def __call__(self, epoch, model, generatedMols, validMols=None, **kwargs):
        if self.finalOnly and epoch != -1:
            return None

        self._initialize_dual_cache(
            model, validMols if validMols is not None else [])

        smiles_generated = model.notation.toSMILES(
            generatedMols[:self.sampleQuantity])
        generated_props = self._calculate_properties_optimized(
            smiles_generated)

        results = {
            'generated_mw_mean': np.mean(generated_props['mw']) if generated_props['mw'] else 0,
            'generated_mw_std': np.std(generated_props['mw']) if generated_props['mw'] else 0,
            'generated_logp_mean': np.mean(generated_props['logp']) if generated_props['logp'] else 0,
            'generated_logp_std': np.std(generated_props['logp']) if generated_props['logp'] else 0,
            'generated_qed_mean': np.mean(generated_props['qed']) if generated_props['qed'] else 0,
            'generated_qed_std': np.std(generated_props['qed']) if generated_props['qed'] else 0,
            'generated_sascore_mean': np.mean(generated_props['sascore']) if generated_props['sascore'] else 0,
            'generated_sascore_std': np.std(generated_props['sascore']) if generated_props['sascore'] else 0,
            'generated_lipinski_violations': np.mean(generated_props['lipinski_violations']) * 100 if generated_props['lipinski_violations'] else 0,

            **self._pretraining_stats,
            **self._tfl_stats,

            'tfl_molecules_data': self._cached_tfl_properties,
            'generated_molecules_data': generated_props
        }

        return results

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
