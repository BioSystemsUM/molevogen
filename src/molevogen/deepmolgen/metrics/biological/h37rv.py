from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np
from rdkit import Chem, rdBase

from ..base import baseMetric
from ..utils import cleanGeneratedMol
from ...torcha.base_model import baseModel

rdBase.DisableLog('rdApp.error')

import molevogen as _molevogen_pkg
_DEFAULT_H37RV_PATH = os.path.join(
    os.path.dirname(_molevogen_pkg.__file__),
    'molevo', 'predictiveModels', 'h37rv_reg_deployment'
)


class h37rvMetric(baseMetric):
    """
    Tracks H37Rv antimicrobial activity of generated molecules during training
    using the regression model from h37rv_reg_deployment.

    Reports:
      - mean mic_log (higher = more potent; active threshold: mic_log > -1, i.e. MIC < 10 μM)
      - % active molecules (mic_log > -1)
      - mean MIC in μM
    """

    def __init__(self, sampleQuantity=1024, h37rv_model_path=None, gpu=0, device='cuda', **kwargs):
        super(h37rvMetric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity
        self.h37rv_model_path = h37rv_model_path or _DEFAULT_H37RV_PATH
        self.gpu = gpu
        self.device = device
        self.predictor = None

    def _initialize_predictor(self):
        if self.predictor is None:
            try:
                sys.path.append(self.h37rv_model_path)
                from reg_api import H37RvPredictor  # type: ignore[import]
                self.predictor = H37RvPredictor(
                    deployment_dir=self.h37rv_model_path,
                    gpu=self.gpu,
                    device=self.device,
                )
                print(f"\t\t\tH37Rv predictor initialized from {self.h37rv_model_path} (gpu={self.gpu}, device={self.device})")
            except ImportError as e:
                print(f"\t\t\tWarning: Could not import reg_api from {self.h37rv_model_path}: {e}")
                raise

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        self._initialize_predictor()

        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)

        cleanedMOLS = [cleanGeneratedMol(mol, model.notation) for mol in generatedMOLS]
        generatedSMILES = model.notation.toSMILES(cleanedMOLS)

        valid_smiles = []
        for smi in generatedSMILES:
            try:
                if smi and Chem.MolFromSmiles(smi) is not None:
                    valid_smiles.append(smi)
            except Exception:
                continue

        print(f"\t\t\tH37Rv prediction: {len(valid_smiles)}/{len(generatedSMILES)} valid molecules")

        if not valid_smiles:
            return {
                'mic_log': [],
                'mic_uM': [],
                'active': [],
                'active_rate': 0.0,
                'mean_mic_log': None,
                'mean_mic_uM': None,
                'valid_count': 0,
                'total_generated': len(generatedSMILES),
            }

        try:
            if self.predictor is None:
                raise RuntimeError("H37Rv predictor is not initialized")
            predictions = self.predictor.predict(valid_smiles)

            mic_log = predictions['mic_log']
            mic_uM  = predictions['mic_uM']
            active  = predictions['active']

            active_rate   = sum(active) / len(active) * 100
            mean_mic_log  = float(np.mean(mic_log))
            mean_mic_uM   = float(np.mean(mic_uM))

            print(f"\t\t\tH37Rv activity (Epoch {currentEpoch}):")
            print(f"\t\t\t  Active rate:   {active_rate:.1f}%  (MIC < 10 μM)")
            print(f"\t\t\t  Mean mic_log:  {mean_mic_log:.3f}  (higher = more potent)")
            print(f"\t\t\t  Mean MIC:      {mean_mic_uM:.2f} μM")

            return {
                'mic_log': mic_log,
                'mic_uM': mic_uM,
                'active': active,
                'active_rate': active_rate,
                'mean_mic_log': mean_mic_log,
                'mean_mic_uM': mean_mic_uM,
                'valid_count': len(valid_smiles),
                'total_generated': len(generatedSMILES),
            }

        except Exception as e:
            print(f"\t\t\tError in H37Rv prediction: {e}")
            return {
                'mic_log': [],
                'mic_uM': [],
                'active': [],
                'active_rate': 0.0,
                'mean_mic_log': None,
                'mean_mic_uM': None,
                'valid_count': len(valid_smiles),
                'total_generated': len(generatedSMILES),
            }

    def name(self):
        return "h37rv_eval"

    def __getstate__(self):
        return {
            "sampleQuantity": self.sampleQuantity,
            "epochTrigger": self.epochTrigger,
            "h37rv_model_path": self.h37rv_model_path,
            "gpu": self.gpu,
            "device": self.device,
        }

    def __setstate__(self, params):
        self.sampleQuantity = params["sampleQuantity"]
        self.epochTrigger = params["epochTrigger"]
        self.h37rv_model_path = params.get("h37rv_model_path", _DEFAULT_H37RV_PATH)
        self.gpu = params.get("gpu", 0)
        self.device = params.get("device", "cuda")
        self.predictor = None


def h37rvEvery1():
    """H37Rv regression prediction every epoch"""
    return h37rvMetric(epochTrigger=1)


def h37rvEvery5():
    """H37Rv regression prediction every 5 epochs"""
    return h37rvMetric(epochTrigger=5)


def h37rvEvery10():
    """H37Rv regression prediction every 10 epochs"""
    return h37rvMetric(epochTrigger=10)


def h37rvFinalOnly():
    """H37Rv regression prediction only at final epoch"""
    return h37rvMetric(epochTrigger=-1)
