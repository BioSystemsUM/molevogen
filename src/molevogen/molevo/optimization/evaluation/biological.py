import sys
import numpy as np
from rdkit import Chem

from ..tartarus.filter_ import process_molecule
from .base import EvaluationFunction


class TartarusFilter(EvaluationFunction):
    """
    Evaluation function that rewards molecules for passing Tartarus filtering criteria.
    This includes Lipinski's rule of five, PAINS filtering, synthetic accessibility,
    QED score, and various structural constraints.
    """

    def __init__(self, maximize=True, worst_fitness=0.0):
        """
        Initialize TartarusFilter evaluation function.

        Args:
            maximize (bool): Whether to maximize (True) or minimize (False) the fitness
            worst_fitness (float): Worst possible fitness value
        """
        self.maximize = maximize
        self.worst_fitness = worst_fitness

    def method_str(self):
        return "TartarusFilter"

    def _get_fitness_single(self, smi):
        """
        Calculate filter-passing score for a single molecule.
        Returns a score from 0.0 (fails all filters) to 1.0 (passes all filters).
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, QED
            from rdkit.Chem.Crippen import MolLogP
            from rdkit.Chem.Descriptors import ExactMolWt
            from rdkit.Chem.Lipinski import NumHAcceptors, NumHDonors
            import pandas as pd
            import os

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return self.worst_fitness

            score = 0.0
            # Total number of checks (Lipinski=4, RotBonds=1, TPSA=1, Charge/Radicals=1)
            max_score = 7.0

            # 1. Lipinski's Rule of Five (4 checks)
            try:
                if MolLogP(mol) <= 5:
                    score += 1.0
                if NumHAcceptors(mol) <= 10:
                    score += 1.0
                if NumHDonors(mol) <= 5:
                    score += 1.0
                if 100 <= ExactMolWt(mol) <= 500:
                    score += 1.0
            except:
                pass
            #     pass

            # 4. Rotatable bonds check (<= 10)
            try:
                if Descriptors.NumRotatableBonds(mol) <= 10:
                    score += 1.0
            except:
                pass

            # 5. TPSA check (<= 140)
            try:
                if Descriptors.TPSA(mol) <= 140:
                    score += 1.0
            except:
                pass

            # 6. No charged molecules and no radicals
            try:
                import rdkit.Chem.rdmolops as rdcmo
                import rdkit.Chem.Descriptors as rdcd
                if rdcmo.GetFormalCharge(mol) == 0 and rdcd.NumRadicalElectrons(mol) == 0:
                    score += 1.0
            except:
                pass

            # Normalize score to 0-1 range
            normalized_score = score / max_score

            return normalized_score if self.maximize else (1.0 - normalized_score)

        except Exception as e:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        Calculate filter-passing score for a batch of molecules.
        """
        listScore = []
        for mol in listMols:
            if mol:
                try:
                    smi = Chem.MolToSmiles(mol)
                    listScore.append(self._get_fitness_single(smi))
                except:
                    listScore.append(self.worst_fitness)
            else:
                listScore.append(self.worst_fitness)

        return listScore


class MTBInhibitionPrediction(EvaluationFunction):
    """
    MTB (Mycobacterium tuberculosis) antimicrobial activity prediction evaluation function.

    Predicts antimicrobial activity against M. tuberculosis using a pre-trained model.
    The model predicts three tasks:
    - H37Rv inhibition: Activity against standard M. tuberculosis strain
    - Resistance inhibition: Activity against drug-resistant strains  
    - MDR inhibition: Activity against multi-drug resistant strains

    Args:
        task (str): Which prediction task to use. Options:
                   - 'h37rv': H37Rv inhibition (default)
                   - 'resistant': Resistant strain inhibition
                   - 'mdr': Multi-drug resistant inhibition
                   - 'average': Average of all three tasks
                   - 'max': Maximum of all three tasks
                   - 'average_h37rv_resistant': Average of H37Rv and Resistant only (excludes MDR)
        deployment_dir (str, optional): Path to MTB model deployment directory
        maximize (bool): Whether to maximize the score (default: True)
        worst_fitness (float): Score for invalid molecules (default: 0.0)
    """

    def __init__(self, task='h37rv', deployment_dir=None, maximize=True, worst_fitness=0.0):
        super(MTBInhibitionPrediction, self).__init__(
            maximize=maximize, worst_fitness=worst_fitness)

        self.task = task.lower()
        self.deployment_dir = deployment_dir

        # Validate task parameter
        valid_tasks = ['h37rv', 'resistant', 'mdr',
                       'average', 'max', 'average_h37rv_resistant']
        if self.task not in valid_tasks:
            raise ValueError(
                f"Invalid task '{task}'. Must be one of: {valid_tasks}")

        # Initialize MTB predictor (lazy loading)
        self._predictor = None
        self._predictor_initialized = False

        print(f"🦠 MTBInhibitionPrediction initialized")
        print(f"   Task: {self.task}")
        print(
            f"   Deployment dir: {deployment_dir or 'REQUIRED - must be specified in config'}")

    def _initialize_predictor(self):
        """Initialize MTB predictor (lazy loading to avoid import issues)"""
        if self._predictor_initialized:
            return

        try:
            # Add MTB deployment package to path
            import sys
            import os
            import importlib

            # Use the deepgen copy of MTB deployment if sweetea deployment_dir is not working
            if self.deployment_dir and os.path.exists(self.deployment_dir):
                mtb_path = self.deployment_dir
            else:
                raise FileNotFoundError(
                    f"MTB deployment directory not found: {self.deployment_dir}. "
                    "Set 'mtb_deployment_dir' in your config to a valid path."
                )

            # Expand and validate path
            expanded_path = os.path.expanduser(mtb_path)
            if not os.path.exists(expanded_path):
                raise FileNotFoundError(
                    f"MTB deployment directory not found: {expanded_path}")

            # Add to path if not already there
            if expanded_path not in sys.path:
                sys.path.insert(0, expanded_path)

            # Import and initialize predictor (no deployment_dir argument like deepgen)
            try:
                import mtb_api  # type: ignore[import]
                MTBPredictor = getattr(mtb_api, 'MTBPredictor', None)
                if MTBPredictor is None:
                    raise AttributeError(
                        "MTBPredictor not found in mtb_api module")
                self._predictor = MTBPredictor()
            except ImportError as ie:
                raise ImportError(
                    f"Could not import mtb_api from {expanded_path}. "
                    f"Ensure mtb_api module exists in the deployment directory: {ie}") from ie

            print(f"✅ MTB predictor loaded from: {expanded_path}")

        except Exception as e:
            print(f"❌ Failed to initialize MTB predictor: {e}")
            self._predictor = None

        self._predictor_initialized = True

    def _extract_task_score(self, predictions_dict):
        """Extract score for specified task from MTB predictions"""
        if self.task == 'h37rv':
            return predictions_dict['h37rv']
        elif self.task == 'resistant':
            return predictions_dict['resistant']
        elif self.task == 'mdr':
            return predictions_dict['mdr']
        elif self.task == 'average':
            # Average of all three tasks
            return (predictions_dict['h37rv'] + predictions_dict['resistant'] + predictions_dict['mdr']) / 3.0
        elif self.task == 'max':
            # Maximum of all three tasks
            return max(predictions_dict['h37rv'], predictions_dict['resistant'], predictions_dict['mdr'])
        elif self.task == 'average_h37rv_resistant':
            # Average of only H37Rv and Resistant (excludes MDR)
            return (predictions_dict['h37rv'] + predictions_dict['resistant']) / 2.0
        else:
            # Should not happen due to validation in __init__
            return predictions_dict['h37rv']

    def _get_fitness_single(self, candidate):
        """
        Predict MTB inhibition for single molecule

        Args:
            candidate (str or Mol): SMILES string or RDKit Mol object

        Returns:
            float: MTB inhibition probability (0-1)
        """
        # Initialize predictor if needed
        self._initialize_predictor()

        # Convert input to SMILES and validate
        try:
            if isinstance(candidate, str):
                # Input is SMILES string
                mol = Chem.MolFromSmiles(candidate)
                if mol is None:
                    return self.worst_fitness
                smiles = candidate
            else:
                # Input is likely RDKit Mol object
                if candidate is None:
                    return self.worst_fitness
                smiles = Chem.MolToSmiles(candidate)
                if not smiles:
                    return self.worst_fitness
        except Exception:
            return self.worst_fitness

        # Return worst fitness if predictor failed to initialize
        if self._predictor is None:
            return self.worst_fitness

        try:
            # Get MTB predictions using SMILES
            result = self._predictor.predict_single_dict(smiles)

            # Extract task-specific score
            score = self._extract_task_score(result)

            return float(score)

        except Exception as e:
            print(f"Warning: MTB prediction failed for {candidate}: {e}")
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        Predict MTB inhibition for batch of molecules

        Args:
            listMols (List[str]): List of SMILES strings

        Returns:
            List[float]: List of MTB inhibition probabilities
        """
        # Initialize predictor if needed
        self._initialize_predictor()

        # Return worst fitness for all if predictor failed
        if self._predictor is None:
            return [self.worst_fitness] * len(listMols)

        # Filter valid molecules and convert to SMILES, tracking indices
        valid_smiles = []
        valid_indices = []

        for i, mol_input in enumerate(listMols):
            try:
                # Handle both SMILES strings and RDKit Mol objects
                if isinstance(mol_input, str):
                    # Input is a SMILES string
                    mol = Chem.MolFromSmiles(mol_input)
                    if mol is not None:
                        valid_smiles.append(mol_input)
                        valid_indices.append(i)
                else:
                    # Input is likely a RDKit Mol object
                    if mol_input is not None:
                        smiles = Chem.MolToSmiles(mol_input)
                        if smiles:
                            valid_smiles.append(smiles)
                            valid_indices.append(i)
            except Exception:
                # Skip invalid molecules
                continue

        # Initialize results with worst fitness
        results = [self.worst_fitness] * len(listMols)

        if not valid_smiles:
            return results

        try:
            # Batch prediction for valid SMILES
            batch_predictions = self._predictor.predict(valid_smiles)

            # Extract task-specific scores
            for idx, valid_idx in enumerate(valid_indices):
                predictions = {
                    'h37rv': batch_predictions['h37rv'][idx],
                    'resistant': batch_predictions['resistant'][idx],
                    'mdr': batch_predictions['mdr'][idx]
                }

                score = self._extract_task_score(predictions)
                results[valid_idx] = float(score)

        except Exception as e:
            print(f"Warning: MTB batch prediction failed: {e}")
            # Keep worst_fitness for all molecules

        return results

    def method_str(self):
        return f"MTB_Antimicrobial"
