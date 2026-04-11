import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem import EnumerateStereoisomers
from rdkit.Chem.EnumerateStereoisomers import StereoEnumerationOptions

from .base import EvaluationFunction, AggregatedSum
from .physicochemical import logP, syntheticAccessibility, numberLargeRings


class simpleChain(EvaluationFunction):
    """ Filter simple chains """

    def __init__(self):
        super(simpleChain, self).__init__(maximize=True, worst_fitness=100.0)

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if mol:
            if len(set(Chem.MolToSmiles(mol))-set(['C', 'O', '=', '(', ')'])) == 0:
                return self.worst_fitness
            else:
                return -1.0
        else:
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        candidate :  Candidate beeing evaluated
        """
        listScore = []
        for mol in listMols:
            if mol:
                if len(set(Chem.MolToSmiles(mol))-set(['C', 'O', '=', '(', ')'])) == 0:
                    listScore.append(self.worst_fitness)
                else:
                    listScore.append(-1.0)

            else:
                listScore.append(self.worst_fitness)

        return listScore

    def method_str(self):
        return "chains"


class Stereoisomers(EvaluationFunction):
    """ Stereoisomer Count Evaluation Function """

    def __init__(self):
        super(Stereoisomers, self).__init__(maximize=True, worst_fitness=0.0)
        self.opt = StereoEnumerationOptions(unique=True)

    def _get_fitness_single(self, candidate):
        """ candidate :  Candidate beeing evaluated """

        mol = Chem.MolFromSmiles(candidate)

        if mol:
            chiralCount = EnumerateStereoisomers.GetStereoisomerCount(
                mol, options=self.opt)
            if chiralCount < 5:
                score = 1                   # ]0;5[     -> 1
            else:
                # [5;+inf]  -> 1/ln(Count*100)
                score = 1.0 / np.log(chiralCount*100.0)

        else:
            score = self.worst_fitness

        return score

    def _get_fitness_batch(self, listMols):
        """ candidate :  Candidate beeing evaluated """

        listScore = np.full(len(listMols), self.worst_fitness)

        for i, mol in enumerate(listMols):
            if mol:
                count = EnumerateStereoisomers.GetStereoisomerCount(
                    mol, options=self.opt)
                if count < 5:
                    listScore[i] = 1.0
                else:
                    listScore[i] = 1.0 / np.log(count * 100.0)

        return listScore

    def method_str(self):
        return "Stereoisomer count"


class similarityToInitial(EvaluationFunction):
    """ Filter not similar to starting molecules """

    def __init__(self, initial_population, threshold=0.4, constraint=True):
        super(similarityToInitial, self).__init__(
            maximize=True, worst_fitness=-100.0)

        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        self.init_fingerprints = [_morgan_gen.GetSparseCountFingerprint(
            Chem.MolFromSmiles(ith_smi)) for ith_smi in initial_population]
        self.threshold = threshold
        self.constraint = constraint

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if mol:
            _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
            fp = _morgan_gen.GetSparseCountFingerprint(mol)
            similarities = DataStructs.BulkTanimotoSimilarity(
                fp, self.init_fingerprints)

            if not self.constraint:
                return max(similarities)

            elif max(similarities) >= self.threshold:
                return 0.0

        return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        listScores = []

        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        for mol in listMols:
            if mol:
                fp = _morgan_gen.GetSparseCountFingerprint(mol)
                similarities = DataStructs.BulkTanimotoSimilarity(
                    fp, self.init_fingerprints)

                if not self.constraint:
                    listScores.append(max(similarities))
                elif max(similarities) >= self.threshold:
                    # listScores.append(0.0)
                    listScores.append(200+max(similarities))
                else:
                    listScores.append(max(similarities)*100)
            else:
                listScores.append(self.worst_fitness)

        return listScores

    def method_str(self):
        return "similarity"


class constrained_PlogP_improvement(EvaluationFunction):
    """ Similarity to starting molecules """

    def __init__(self, initial_population):
        super(constrained_PlogP_improvement, self).__init__(
            maximize=True, worst_fitness=-100.0)

        self.initial_population = initial_population
        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        self.init_fingerprints = [_morgan_gen.GetSparseCountFingerprint(
            Chem.MolFromSmiles(ith_smi)) for ith_smi in self.initial_population]
        self.score = AggregatedSum(
            [logP(), syntheticAccessibility(), numberLargeRings()], [1, -1, -1])

    def _get_fitness_single(self, candidate):

        mol = Chem.MolFromSmiles(candidate)
        if mol:
            _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
            fp = _morgan_gen.GetSparseCountFingerprint(mol)
            similarities = DataStructs.BulkTanimotoSimilarity(
                fp, self.init_fingerprints)

            closest_initial_smi = self.initial_population[similarities.index(
                max(similarities))]
            candidate_score = self.score(
                candidate, batched=False)
            initial_score = self.score(closest_initial_smi, batched=False)

            if candidate_score is not None and initial_score is not None:
                improvement = candidate_score - initial_score
            else:
                improvement = self.worst_fitness

            return improvement

        return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        listScores = []

        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        for mol in listMols:
            if mol:
                fp = _morgan_gen.GetSparseCountFingerprint(mol)
                similarities = DataStructs.BulkTanimotoSimilarity(
                    fp, self.init_fingerprints)

                closest_initial_mol = Chem.MolFromSmiles(
                    self.initial_population[similarities.index(max(similarities))])

                candidate_scores = self.score([mol], batched=True)
                initial_scores = self.score(
                    [closest_initial_mol], batched=True)

                if candidate_scores is not None and initial_scores is not None and len(candidate_scores) > 0 and len(initial_scores) > 0:
                    candidate_score = candidate_scores[0]
                    initial_score = initial_scores[0]
                    if candidate_score is not None and initial_score is not None:
                        improvement = candidate_score - initial_score
                    else:
                        improvement = self.worst_fitness
                else:
                    improvement = self.worst_fitness

                listScores.append(improvement)

            else:
                listScores.append(self.worst_fitness)

        return listScores

    def method_str(self):
        return "similarity"


class NoveltyFilter(EvaluationFunction):
    """
    Novelty evaluation function to ensure generated molecules are sufficiently different from training set.

    Computes maximum Tanimoto similarity between a candidate molecule and all molecules in the 
    training set. Returns 1.0 if novel enough (max similarity ≤ threshold), 0.0 if too similar.

    Args:
        training_data_path (str): Path to file containing training set SMILES (one per line)
        similarity_threshold (float): Maximum allowed similarity to training set (default: 0.7)
        maximize (bool): Whether to maximize novelty score (default: True)
        worst_fitness (float): Score for invalid molecules or computation failures (default: 0.0)
    """

    def __init__(self, training_data_path, similarity_threshold=0.7, continuous=False, maximize=True, worst_fitness=0.0):
        super(NoveltyFilter, self).__init__(
            maximize=maximize, worst_fitness=worst_fitness)
        self.similarity_threshold = similarity_threshold
        self.continuous = continuous
        self.training_fingerprints = []
        self.training_count = 0

        mode = 'Continuous (1 - max_similarity)' if continuous else f'Binary (threshold ≤{similarity_threshold})'
        print("Novelty Filter initialized")
        print(f"   Training data: {training_data_path}")
        print(f"   Mode: {mode}")

        # Load and precompute fingerprints for training set
        self._load_training_data(training_data_path)

    def _load_training_data(self, training_data_path):
        """Load training set SMILES and precompute Morgan fingerprints"""
        try:
            import os
            if not os.path.exists(training_data_path):
                print(
                    f"❌ Warning: Training data file not found: {training_data_path}")
                return

            with open(training_data_path, 'r') as f:
                training_smiles = [line.strip() for line in f if line.strip()]

            print(f"   Loading {len(training_smiles)} training molecules...")

            # Precompute fingerprints for efficient similarity calculation
            _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
            valid_fps = 0
            for smi in training_smiles:
                try:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        # Use Morgan fingerprints (ECFP4) for similarity calculation
                        fp = _morgan_gen.GetSparseCountFingerprint(mol)
                        self.training_fingerprints.append(fp)
                        valid_fps += 1
                except Exception:
                    continue  # Skip invalid SMILES

            self.training_count = valid_fps
            print(f"   ✅ Loaded {valid_fps} valid training fingerprints")

        except Exception as e:
            print(f"❌ Error loading training data: {e}")
            self.training_fingerprints = []
            self.training_count = 0

    def _get_fitness_single(self, candidate):
        """
        Calculate novelty score for single molecule against training set

        Args:
            candidate (str): SMILES string

        Returns:
            float: Novelty score. Continuous mode: 1 - max_similarity.
                   Binary mode: 1.0 (novel) or 0.0 (too similar).
        """
        try:
            # Handle both SMILES strings and RDKit Mol objects
            if isinstance(candidate, str):
                mol = Chem.MolFromSmiles(candidate)
            else:
                mol = candidate

            if mol is None:
                return self.worst_fitness

            # If no training data loaded, consider everything novel
            if not self.training_fingerprints:
                return 1.0

            # Compute Morgan fingerprint for candidate
            _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
            candidate_fp = _morgan_gen.GetSparseCountFingerprint(mol)

            # Find maximum Tanimoto similarity to training set
            max_similarity = 0.0
            for train_fp in self.training_fingerprints:
                similarity = DataStructs.TanimotoSimilarity(
                    candidate_fp, train_fp)
                max_similarity = max(max_similarity, similarity)

                # Early stopping only in binary mode
                if not self.continuous and max_similarity > self.similarity_threshold:
                    return 0.0  # Too similar to training data

            if self.continuous:
                return 1.0 - max_similarity

            # Binary mode
            return 1.0 if max_similarity <= self.similarity_threshold else 0.0

        except Exception as e:
            print(f"Warning: Novelty evaluation failed for {candidate}: {e}")
            return self.worst_fitness

    def _get_fitness_batch(self, listMols):
        """
        Calculate novelty scores for batch of molecules

        Args:
            listMols (List[str]): List of SMILES strings

        Returns:
            List[float]: List of novelty scores
        """
        scores = []

        for mol in listMols:
            if mol:
                try:
                    # Convert to SMILES if needed
                    if hasattr(mol, 'GetNumAtoms'):  # RDKit Mol object
                        smi = Chem.MolToSmiles(mol)
                    else:  # Assume SMILES string
                        smi = str(mol)

                    score = self._get_fitness_single(smi)
                    scores.append(score)

                except Exception:
                    scores.append(self.worst_fitness)
            else:
                scores.append(self.worst_fitness)

        return scores

    def method_str(self):
        return "Novelty_Filter"
