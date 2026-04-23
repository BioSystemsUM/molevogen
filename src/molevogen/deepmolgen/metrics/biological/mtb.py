from __future__ import annotations

import os
import sys
from typing import List, Optional

from rdkit import Chem, rdBase

from ..base import baseMetric
from ..utils import cleanGeneratedMol
from ...torcha.base_model import baseModel



rdBase.DisableLog('rdApp.error')


class mtbMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, mtb_model_path=None, **kwargs):
        super(mtbMetric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity
        _default_mtb_path = os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', 'predictiveModels', 'mtb_model_deployment')
        self.mtb_model_path = mtb_model_path or os.path.abspath(_default_mtb_path)
        self.predictor = None

    def _initialize_mtb_predictor(self):
        """Initialize MTB predictor only when needed"""
        if self.predictor is None:
            try:
                sys.path.append(self.mtb_model_path)
                from mtb_api import MTBPredictor    # type: ignore[import]
                self.predictor = MTBPredictor()
                print(
                    f"\t\t\tMTB predictor initialized from {self.mtb_model_path}")
            except ImportError as e:
                print(
                    f"\t\t\tWarning: Could not import mtb_api from {self.mtb_model_path}: {e}")
                raise

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        self._initialize_mtb_predictor()

        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)

        cleanedMOLS = []
        for mol in generatedMOLS:
            cleanedMOLS.append(cleanGeneratedMol(mol, model.notation))

        generatedSMILES = model.notation.toSMILES(cleanedMOLS)

        valid_smiles = []
        rdBase.DisableLog('rdApp.error')

        for smi in generatedSMILES:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    valid_smiles.append(smi)
            except Exception:
                continue

        print(
            f"\t\t\tMTB prediction: {len(valid_smiles)}/{len(generatedSMILES)} valid molecules")

        if len(valid_smiles) == 0:
            return {
                'h37rv_probabilities': [],
                'resistant_probabilities': [],
                'mdr_probabilities': [],
                'h37rv_predictions': [],
                'resistant_predictions': [],
                'mdr_predictions': [],
                'valid_smiles_count': 0,
                'total_generated_count': len(generatedSMILES)
            }

        try:
            if self.predictor is None:
                raise RuntimeError("MTB predictor failed to initialize")
            predictions = self.predictor.predict(valid_smiles)

            h37rv_probs = list(predictions['h37rv'])
            resistant_probs = list(predictions['resistant'])
            mdr_probs = list(predictions['mdr'])

            h37rv_preds = [1 if prob > 0.5 else 0 for prob in h37rv_probs]
            resistant_preds = [1 if prob >
                               0.5 else 0 for prob in resistant_probs]
            mdr_preds = [1 if prob > 0.5 else 0 for prob in mdr_probs]

            h37rv_active_rate = sum(h37rv_preds) / \
                len(h37rv_preds) * 100 if h37rv_preds else 0
            resistant_active_rate = sum(
                resistant_preds) / len(resistant_preds) * 100 if resistant_preds else 0
            mdr_active_rate = sum(mdr_preds) / \
                len(mdr_preds) * 100 if mdr_preds else 0

            print("\t\t\tMTB activity rates:")
            print(f"\t\t\t  H37Rv: {h37rv_active_rate:.1f}% active")
            print(f"\t\t\t  Resistant: {resistant_active_rate:.1f}% active")
            print(f"\t\t\t  MDR: {mdr_active_rate:.1f}% active")

            return {
                'h37rv_probabilities': h37rv_probs,
                'resistant_probabilities': resistant_probs,
                'mdr_probabilities': mdr_probs,
                'h37rv_predictions': h37rv_preds,
                'resistant_predictions': resistant_preds,
                'mdr_predictions': mdr_preds,
                'h37rv_active_rate': h37rv_active_rate,
                'resistant_active_rate': resistant_active_rate,
                'mdr_active_rate': mdr_active_rate,
                'valid_smiles_count': len(valid_smiles),
                'total_generated_count': len(generatedSMILES)
            }

        except Exception as e:
            print(f"\t\t\tError in MTB prediction: {e}")
            return {
                'h37rv_probabilities': [],
                'resistant_probabilities': [],
                'mdr_probabilities': [],
                'h37rv_predictions': [],
                'resistant_predictions': [],
                'mdr_predictions': [],
                'valid_smiles_count': len(valid_smiles),
                'total_generated_count': len(generatedSMILES)
            }

    def name(self):
        return "mtb_eval"

    def __getstate__(self):
        return {"sampleQuantity": self.sampleQuantity, "epochTrigger": self.epochTrigger, "mtb_model_path": self.mtb_model_path}

    def __setstate__(self, params):
        self.sampleQuantity = params["sampleQuantity"]
        self.epochTrigger = params["epochTrigger"]
        _default_mtb_path = os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', 'predictiveModels', 'mtb_model_deployment')
        self.mtb_model_path = params.get(
            "mtb_model_path", os.path.abspath(_default_mtb_path))
        self.predictor = None


def mtbEvery1():
    """MTB antimicrobial prediction analysis every epoch"""
    return mtbMetric(epochTrigger=1)


def mtbEvery5():
    """MTB antimicrobial prediction analysis every 5 epochs"""
    return mtbMetric(epochTrigger=5)


def mtbEvery10():
    """MTB antimicrobial prediction analysis every 10 epochs"""
    return mtbMetric(epochTrigger=10)


def mtbFinalOnly():
    """MTB antimicrobial prediction analysis only at final epoch"""
    return mtbMetric(epochTrigger=-1)
