from __future__ import annotations

from typing import List, Optional

import numpy as np
import requests

from ..base import baseMetric
from ...torcha.base_model import baseModel


class sweetnessMetric(baseMetric):
    def __init__(self, sampleQuantity=1024, gpu='1', **kwargs):
        super(sweetnessMetric, self).__init__(**kwargs)
        self.sampleQuantity = sampleQuantity
        self.gpu = gpu

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
        generatedMOLS = [mol.replace(model.notation.padToken, "").replace(model.notation.startToken, "").split(
            model.notation.endToken)[0] for mol in generatedMOLS]

        generatedSMILES = model.notation.toSMILES(generatedMOLS)

        data_smiles = {'SMILES': generatedSMILES, 'gpu': self.gpu}

        # before using this function, create a pod and run the classification container
        scores = requests.post(
            'http://localhost:5000/predict', json=data_smiles, timeout=30)
        final_scores = np.array(scores.json())
        final_scores[final_scores < 0.0] = 0.0

        return final_scores

    def name(self):
        return "sweetness_eval"

    def __getstate__(self):
        return {"sampleQuantity": self.sampleQuantity, "epochTrigger": self.epochTrigger}

    def __setstate__(self, params):
        self.sampleQuantity = params["sampleQuantity"]
        self.epochTrigger = params["epochTrigger"]
