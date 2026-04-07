import sys
import os
import importlib
import numpy as np
from rdkit import Chem

from .base import EvaluationFunction


class H37RvRegressionPrediction(EvaluationFunction):
    """
    H37Rv regression evaluation function using the standalone deployment model.

    Predicts mic_log = -log10(MIC_uM) for M. tuberculosis H37Rv strain.
    Higher mic_log → lower MIC → more potent antimicrobial.

    The fitness score is normalized to [0, 1] using a sigmoid-like mapping:
        score = sigmoid(mic_log - threshold)
    where threshold = -1.0 (MIC = 10 μM boundary).

    Args:
        deployment_dir (str): Path to h37rv_reg_deployment directory
        score_mode (str): How to convert mic_log to fitness:
            - 'sigmoid': smooth 0-1 via sigmoid around threshold (default)
            - 'linear_clamp': linear map from [mic_log_min, mic_log_max] to [0, 1]
            - 'raw': raw mic_log value (not bounded to 0-1)
            - 'binary': 1.0 if active (mic_log > threshold), else 0.0
        sigmoid_steepness (float): Steepness of sigmoid curve (default: 2.0).
            Higher = sharper transition at threshold. Range 2-5 recommended for EA.
        mic_log_threshold (float): Boundary for active classification (default: -1.0)
        gpu (int): Physical GPU index for KPGT embedding subprocess (default: 0)
        device (str): Torch device for regression DNN inference: 'cpu', 'cuda', 'auto' (default: 'cuda')
        maximize (bool): Whether to maximize the score (default: True)
        worst_fitness (float): Score for invalid molecules (default: 0.0)
    """

    def __init__(self, deployment_dir=None, score_mode='sigmoid',
                 sigmoid_steepness=2.0,
                 mic_log_threshold=-1.0, gpu=0, device='cuda',
                 maximize=True, worst_fitness=0.0):
        super().__init__(maximize=maximize, worst_fitness=worst_fitness)

        self.deployment_dir = deployment_dir
        self.score_mode = score_mode
        self.sigmoid_steepness = sigmoid_steepness
        self.mic_log_threshold = mic_log_threshold
        self.gpu = gpu
        self.device = device

        self._predictor = None
        self._predictor_initialized = False

        print("H37Rv Regression Prediction initialized")
        print(f"   Score mode: {score_mode}")
        print(f"   Deployment dir: {deployment_dir or 'REQUIRED'}")

    def _initialize_predictor(self):
        if self._predictor_initialized:
            return

        try:
            if self.deployment_dir is None:
                raise FileNotFoundError("deployment_dir is required")

            expanded_path = os.path.expanduser(self.deployment_dir)
            if not os.path.exists(expanded_path):
                raise FileNotFoundError(
                    f"H37Rv deployment directory not found: {expanded_path}")

            if expanded_path not in sys.path:
                sys.path.insert(0, expanded_path)

            reg_api = importlib.import_module("reg_api")
            H37RvPredictor = reg_api.H37RvPredictor
            self._predictor = H37RvPredictor(
                deployment_dir=expanded_path,
                gpu=self.gpu,
                device=self.device,
            )
            print(f"H37Rv regression predictor loaded from: {expanded_path} (gpu={self.gpu}, device={self.device})")

        except Exception as e:
            print(f"Failed to initialize H37Rv predictor: {e}")
            self._predictor = None

        self._predictor_initialized = True

    def _mic_log_to_score(self, mic_log):
        """Convert raw mic_log to fitness score based on score_mode."""
        if self.score_mode == 'sigmoid':
            return float(1.0 / (1.0 + np.exp(-self.sigmoid_steepness * (mic_log - self.mic_log_threshold))))
        elif self.score_mode == 'linear_clamp':
            # Linear map: mic_log in [-3, 1] → [0, 1]
            return float(np.clip((mic_log + 3.0) / 4.0, 0.0, 1.0))
        elif self.score_mode == 'binary':
            return 1.0 if mic_log > self.mic_log_threshold else 0.0
        elif self.score_mode == 'raw':
            return float(mic_log)
        else:
            return float(1.0 / (1.0 + np.exp(-self.sigmoid_steepness * (mic_log - self.mic_log_threshold))))

    def _get_fitness_single(self, candidate):
        self._initialize_predictor()

        try:
            if isinstance(candidate, str):
                mol = Chem.MolFromSmiles(candidate)
                if mol is None:
                    return self.worst_fitness
                smiles = candidate
            else:
                if candidate is None:
                    return self.worst_fitness
                smiles = Chem.MolToSmiles(candidate)
                if not smiles:
                    return self.worst_fitness
        except Exception:
            return self.worst_fitness

        if self._predictor is None:
            return self.worst_fitness

        try:
            result = self._predictor.predict_single_dict(smiles)
            mic_log = result['mic_log']
            return self._mic_log_to_score(mic_log)
        except Exception as e:
            print(f"Warning: H37Rv prediction failed for {candidate}: {e}")
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        self._initialize_predictor()

        if self._predictor is None:
            return [self.worst_fitness] * len(listMols)

        valid_smiles = []
        valid_indices = []

        for i, mol_input in enumerate(listMols):
            try:
                if isinstance(mol_input, str):
                    mol = Chem.MolFromSmiles(mol_input)
                    if mol is not None:
                        valid_smiles.append(mol_input)
                        valid_indices.append(i)
                else:
                    if mol_input is not None:
                        smiles = Chem.MolToSmiles(mol_input)
                        if smiles:
                            valid_smiles.append(smiles)
                            valid_indices.append(i)
            except Exception:
                continue

        results = [self.worst_fitness] * len(listMols)

        if not valid_smiles:
            return results

        try:
            batch_predictions = self._predictor.predict(valid_smiles)
            for idx, valid_idx in enumerate(valid_indices):
                mic_log = batch_predictions['mic_log'][idx]
                results[valid_idx] = self._mic_log_to_score(mic_log)
        except Exception as e:
            print(f"Warning: H37Rv batch prediction failed: {e}")

        return results

    def method_str(self):
        return "H37Rv_Regression"
