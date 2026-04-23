import numpy as np
from typing import Any, cast
from rdkit import Chem
from rdkit.Chem import GetSymmSSSR
from rdkit.Chem import Descriptors, QED as QED_module

from .base import EvaluationFunction
from .. import sascorer

_Descriptors = cast(Any, Descriptors)
qed = QED_module.qed


class logP(EvaluationFunction):
    """
    Octanol–water partition coefficient (logP)

    Args:
        maximize (bool): Whether to maximize or minimize logP.
        worst_fitness (float): Worst fitness value for invalid molecules.
        threshold (float, optional): If provided, returns 1.0 for molecules meeting the threshold,
                                   0.0 otherwise. Threshold behavior depends on maximize parameter:
                                   - If maximize=True: returns 1.0 if logP >= threshold
                                   - If maximize=False: returns 1.0 if logP <= threshold
                                   If None (default), returns raw logP score.
    """

    def __init__(self, maximize=True, worst_fitness=-100.0, threshold=None):
        super(logP, self).__init__(maximize=maximize, worst_fitness=worst_fitness)
        self.threshold = threshold

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""

        mol = Chem.MolFromSmiles(candidate)

        if mol:
            raw_score = _Descriptors.MolLogP(mol)
            if self.threshold is not None:
                if self.maximize:
                    score = 1.0 if raw_score >= self.threshold else 0.0
                else:
                    score = 1.0 if raw_score <= self.threshold else 0.0
            else:
                score = raw_score
        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """candidate :  Candidate beeing evaluated"""

        listScore = []
        for mol in listMols:
            if mol:
                raw_score = _Descriptors.MolLogP(mol)
                if self.threshold is not None:
                    if self.maximize:
                        score = 1.0 if raw_score >= self.threshold else 0.0
                    else:
                        score = 1.0 if raw_score <= self.threshold else 0.0
                else:
                    score = raw_score
                listScore.append(score)
            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "logP"


class QED(EvaluationFunction):
    """
    Quantitative Estimation of Drug-likeness (QED)

    Args:
        threshold (float, optional): If provided, returns 1.0 for molecules with QED >= threshold,
                                   0.0 otherwise. If None (default), returns raw QED score.
    """

    def __init__(self, threshold=None):
        super(QED, self).__init__(maximize=True, worst_fitness=0)
        self.threshold = threshold

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        mol = Chem.MolFromSmiles(candidate)

        if mol:
            raw_score = qed(mol)
            if self.threshold is not None:
                score = 1.0 if raw_score >= self.threshold else 0.0
            else:
                score = raw_score
        else:
            # When molecule fails to parse
            if self.threshold is not None:
                score = 0.0  # Failed molecules don't pass any threshold
            else:
                score = self.worst_fitness  # Use raw worst_fitness only for non-threshold mode

        return score

    def _get_fitness_batch(self, listMols):
        """
        candidate :  Candidate beeing evaluated
        """
        listScore = []
        for mol in listMols:
            if mol:
                try:
                    raw_score = qed(mol)
                    if self.threshold is not None:
                        score = 1.0 if raw_score >= self.threshold else 0.0
                    else:
                        score = raw_score
                    listScore.append(score)
                except Chem.rdchem.MolSanitizeException:
                    # When molecule sanitization fails
                    if self.threshold is not None:
                        # Failed molecules don't pass any threshold
                        listScore.append(0.0)
                    else:
                        listScore.append(self.worst_fitness)
            else:
                # When molecule fails to parse
                if self.threshold is not None:
                    # Failed molecules don't pass any threshold
                    listScore.append(0.0)
                else:
                    listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "QED"


class syntheticAccessibility(EvaluationFunction):
    """
    Synthetic Accessibility (SA)

    Args:
        threshold (float, optional): If provided, returns 1.0 for molecules with SA <= threshold,
                                   0.0 otherwise. If None (default), returns raw SA score.
    """

    def __init__(self, threshold=None):
        super(syntheticAccessibility, self).__init__(maximize=False, worst_fitness=10.0)
        self.threshold = threshold

    def _get_fitness_single(self, candidate):
        """
        candidate :  Candidate beeing evaluated
        """
        mol = Chem.MolFromSmiles(candidate)

        if mol:
            raw_score = sascorer.calculateScore(mol)
            if self.threshold is not None:
                score = 1.0 if raw_score <= self.threshold else 0.0
            else:
                score = raw_score
        else:
            # When molecule fails to parse
            if self.threshold is not None:
                score = 0.0  # Failed molecules don't pass any threshold
            else:
                score = self.worst_fitness  # Use raw worst_fitness only for non-threshold mode

        return score

    def _get_fitness_batch(self, listMols):
        """candidate :  Candidate beeing evaluated"""

        listScore = []
        for mol in listMols:
            if mol:
                raw_score = sascorer.calculateScore(mol)
                if self.threshold is not None:
                    score = 1.0 if raw_score <= self.threshold else 0.0
                else:
                    score = raw_score
                listScore.append(score)
            else:
                # When molecule fails to parse
                if self.threshold is not None:
                    # Failed molecules don't pass any threshold
                    listScore.append(0.0)
                else:
                    # Use raw worst_fitness only for non-threshold mode
                    listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "SA"


class numberLargeRings(EvaluationFunction):
    """number of large rings"""

    def __init__(self):
        super(numberLargeRings, self).__init__(maximize=False, worst_fitness=10.0)

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""

        mol = Chem.MolFromSmiles(candidate)

        if mol:
            ringsSize = [len(ring) for ring in GetSymmSSSR(mol)]

            if len(ringsSize) > 0:  # has rings
                largestRing = max(ringsSize)  # penalize largest ring
                if largestRing > 6:
                    return largestRing - 6.0

            return 0.0

        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """candidate :  Candidate beeing evaluated"""

        listScore = []
        for mol in listMols:
            if mol:
                ringsSize = [len(ring) for ring in GetSymmSSSR(mol)]
                if len(ringsSize) > 0:  # has rings
                    largestRing = max(ringsSize)  # penalize largest ring
                    if largestRing > 6:
                        score = largestRing - 6.0
                    else:
                        score = 0.0
                else:
                    score = 0.0
                listScore.append(score)

            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "largeRings"


class MolecularWeight(EvaluationFunction):
    """Molecular Weight Evaluation Function"""

    def __init__(self):
        super(MolecularWeight, self).__init__(maximize=True, worst_fitness=0.0)

    def _get_fitness_single(self, candidate):
        """candidate :  Candidate beeing evaluated"""
        # check if candidate is a rdkit mol
        if isinstance(candidate, Chem.rdchem.Mol):
            mol = candidate
        else:
            mol = Chem.MolFromSmiles(candidate)

        if mol:
            mol_weight = _Descriptors.MolWt(mol)
            if 100 <= mol_weight <= 500:
                score = 1.0
            else:
                score = np.exp(-((mol_weight - 300) ** 2) / (2 * 100**2))
        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """candidate :  Candidate beeing evaluated"""

        listWeights = []
        for mol in listMols:
            if mol:
                listWeights.append(self._get_fitness_single(mol))

            else:
                listWeights.append(self.worst_fitness)

        return listWeights

    def method_str(self):
        return "Molecular Weight"


class lipinski_rules(EvaluationFunction):
    """
    Enhanced Lipinski's Rule of Five evaluation function.

    Evaluates molecules based on enhanced Lipinski criteria:
    1. Molecular weight window (configurable, default: 250-500 Da)
    2. LogP window (configurable, default: -0.4 to 5.0)
    3. Hydrogen bond donors ≤ 5
    4. Hydrogen bond acceptors ≤ 10
    5. TPSA < 140 Ų (added for better drug-likeness)

    Returns a score from 0-1 where:
    - 1.0: Passes all 5 enhanced rules (drug-like)
    - 0.8: Passes 4 out of 5 rules
    - 0.6: Passes 3 out of 5 rules
    - 0.4: Passes 2 out of 5 rules
    - 0.2: Passes 1 out of 5 rules
    - 0.0: Passes 0 rules (non drug-like)

    Args:
        maximize (bool): Whether to maximize the score (default: True)
        worst_fitness (float): Score for invalid molecules (default: 0.0)
        strict_mode (bool): If True, only return 1.0 or 0.0 (pass/fail).
                           If False, return fractional scores (default: False)
        mw_max (float): Maximum molecular weight threshold (default: 500)
        mw_min (float): Minimum molecular weight threshold (default: 250)
        logp_max (float): Maximum LogP threshold (default: 5.0)
        logp_min (float): Minimum LogP threshold (default: -0.4)
        tpsa_max (float): Maximum TPSA threshold (default: 140)
    """

    def __init__(
        self,
        maximize=True,
        worst_fitness=0.0,
        strict_mode=False,
        mw_max=500,
        mw_min=250,
        logp_max=5.0,
        logp_min=-0.4,
        tpsa_max=140,
    ):
        super(lipinski_rules, self).__init__(maximize=maximize, worst_fitness=worst_fitness)
        self.strict_mode = strict_mode
        self.mw_max = mw_max
        self.mw_min = mw_min
        self.logp_max = logp_max
        self.logp_min = logp_min
        self.tpsa_max = tpsa_max

        print("💊 Enhanced Lipinski Rules initialized")
        print(f"   Mode: {'Strict (pass/fail)' if strict_mode else 'Fractional scoring'}")
        print(
            f"   Rules: MW[{mw_min}-{mw_max}], LogP[{logp_min}-{logp_max}], HBD≤5, HBA≤10, TPSA<{tpsa_max}"
        )

    def _get_fitness_single(self, candidate):
        """
        Evaluate single molecule against Lipinski's Rule of Five

        Args:
            candidate (str or Mol): SMILES string or RDKit Mol object

        Returns:
            float: Lipinski compliance score (0-1)
        """
        try:
            # Handle both SMILES strings and RDKit Mol objects
            if isinstance(candidate, str):
                mol = Chem.MolFromSmiles(candidate)
            else:
                # Assume it's already an RDKit Mol object
                mol = candidate

            if mol is None:
                return self.worst_fitness

            # Calculate enhanced Lipinski descriptors
            mw = _Descriptors.MolWt(mol)  # Molecular weight
            logp = _Descriptors.MolLogP(mol)  # LogP
            # Hydrogen bond donors
            hbd = _Descriptors.NumHDonors(mol)
            # Hydrogen bond acceptors
            hba = _Descriptors.NumHAcceptors(mol)
            # Topological Polar Surface Area
            tpsa = _Descriptors.TPSA(mol)

            # Check each enhanced Lipinski rule
            rules_passed = 0
            total_rules = 5  # Now 5 rules instead of 4

            # Rule 1: Molecular weight window
            if self.mw_min <= mw <= self.mw_max:
                rules_passed += 1

            # Rule 2: LogP window
            if self.logp_min <= logp <= self.logp_max:
                rules_passed += 1

            # Rule 3: Hydrogen bond donors ≤ 5
            if hbd <= 5:
                rules_passed += 1

            # Rule 4: Hydrogen bond acceptors ≤ 10
            if hba <= 10:
                rules_passed += 1

            # Rule 5: TPSA < 140 (new rule for enhanced drug-likeness)
            if tpsa < self.tpsa_max:
                rules_passed += 1

            # Calculate score
            if self.strict_mode:
                # Strict mode: only 1.0 if all rules passed, 0.0 otherwise
                score = 1.0 if rules_passed == total_rules else 0.0
            else:
                # Fractional mode: score based on fraction of rules passed
                score = float(rules_passed) / float(total_rules)

            return score

        except Exception as e:
            print(f"Warning: Lipinski evaluation failed for {candidate}: {e}")
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        Evaluate Lipinski compliance for batch of molecules

        Args:
            listMols (List[str]): List of SMILES strings

        Returns:
            List[float]: List of Lipinski compliance scores
        """
        listScore = []

        for mol in listMols:
            if mol:
                try:
                    # Convert to SMILES if needed
                    if hasattr(mol, "GetNumAtoms"):  # RDKit Mol object
                        smi = Chem.MolToSmiles(mol)
                    else:  # Assume SMILES string
                        smi = str(mol)

                    score = self._get_fitness_single(smi)
                    listScore.append(score)

                except Exception:
                    listScore.append(self.worst_fitness)
            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        mode_str = "Enhanced" if self.strict_mode else "Standard"
        return f"Lipinski_{mode_str}"


class QED_SA_Thresholds(EvaluationFunction):
    """
    Combined QED and Synthetic Accessibility thresholds evaluation function.

    Evaluates molecules based on two drug-likeness criteria:
    - QED (Quantitative Estimation of Drug-likeness) >= threshold
    - SA (Synthetic Accessibility) <= threshold

    Scoring modes:
      Threshold mode (continuous=False, default):
        - 1.0: Passes both QED and SA thresholds (ideal)
        - 0.5: Passes exactly one threshold
        - 0.0: Passes neither threshold

      Continuous mode (continuous=True):
        - Returns (QED + normalized_SA) / 2 where normalized_SA maps
          SA 1→1.0 (easiest) to SA 10→0.0 (hardest).
        - Provides smooth gradient for optimization.

    Args:
        qed_threshold (float): Minimum QED score required (default: 0.3)
        sa_threshold (float): Maximum SA score allowed (default: 4.5)
        continuous (bool): If True, return continuous score instead of ternary (default: False)
        maximize (bool): Whether to maximize the score (default: True)
        worst_fitness (float): Score for invalid molecules (default: 0.0)
    """

    def __init__(
        self,
        qed_threshold=0.3,
        sa_threshold=4.5,
        continuous=False,
        maximize=True,
        worst_fitness=0.0,
    ):
        super(QED_SA_Thresholds, self).__init__(maximize=maximize, worst_fitness=worst_fitness)
        self.qed_threshold = qed_threshold
        self.sa_threshold = sa_threshold
        self.continuous = continuous

        mode = "Continuous" if continuous else f"Threshold (QED≥{qed_threshold}, SA≤{sa_threshold})"
        print(f"📊 QED+SA initialized — mode: {mode}")

    def _get_fitness_single(self, candidate):
        """
        Evaluate single molecule against QED and SA criteria.
        Returns continuous score or ternary threshold score depending on mode.
        """
        # Handle both SMILES strings and RDKit Mol objects
        try:
            if isinstance(candidate, str):
                mol = Chem.MolFromSmiles(candidate)
            else:
                mol = candidate  # Assume it's already a Mol object

            if not mol:
                return self.worst_fitness
        except Exception:
            return self.worst_fitness

        try:
            # Calculate QED score
            from rdkit.Chem.Descriptors import qed

            qed_score = qed(mol)

            # Calculate SA score
            sa_score = sascorer.calculateScore(mol)

            if self.continuous:
                # Continuous mode: smooth gradient for optimization
                # QED is already 0-1 (higher=better)
                # SA ranges 1-10, normalize to 0-1 (higher=better, i.e. easier to synthesize)
                sa_normalized = max(0.0, (10.0 - sa_score) / 9.0)
                return (qed_score + sa_normalized) / 2.0

            # Threshold mode: ternary scoring
            qed_passes = qed_score >= self.qed_threshold
            sa_passes = sa_score <= self.sa_threshold

            if qed_passes and sa_passes:
                return 1.0  # Both thresholds passed
            elif qed_passes or sa_passes:
                return 0.5  # One threshold passed
            else:
                return 0.0  # No thresholds passed

        except Exception:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        Evaluate batch of molecules against QED and SA thresholds.
        """
        scores = []
        for mol in listMols:
            if isinstance(mol, str):
                score = self._get_fitness_single(mol)
            else:
                # Convert RDKit mol to SMILES
                try:
                    smiles = Chem.MolToSmiles(mol)
                    score = self._get_fitness_single(smiles)
                except Exception:
                    score = self.worst_fitness
            scores.append(score)

        return scores

    def method_str(self):
        return "QED+SA_Enhanced"
