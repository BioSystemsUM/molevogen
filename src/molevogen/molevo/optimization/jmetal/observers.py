from jmetal.core.observer import Observer
from jmetal.lab.visualization import StreamingPlot
from molevogen.molevo.optimization.ea import non_dominated_population
from typing import List, TypeVar
import logging
import numpy as np
import copy
import time

S = TypeVar('S')


class VisualizerObserver(Observer):

    def __init__(self,
                 reference_front: List[S] = None,
                 reference_point: list = None,
                 display_frequency: float = 1.0,
                 non_dominated=True) -> None:
        self.figure = None
        self.display_frequency = display_frequency
        self.reference_point = reference_point
        self.reference_front = reference_front
        self.non_dominated = non_dominated

    def update(self, *args, **kwargs):
        evaluations = kwargs['EVALUATIONS']
        solutions = kwargs['SOLUTIONS']

        if solutions:
            if self.figure is None:

                axis_labels = None
                problem = kwargs['PROBLEM']
                if problem and problem.obj_labels:
                    axis_labels = problem.obj_labels

                self.figure = StreamingPlot(reference_point=self.reference_point,
                                            reference_front=self.reference_front,
                                            axis_labels=axis_labels)
                self.figure.plot(solutions)

            if (evaluations % self.display_frequency) == 0:
                # check if reference point has changed
                reference_point = kwargs.get('REFERENCE_POINT', None)
                # negative fitness values are converted to positive
                population = copy.copy(solutions)
                if self.non_dominated:
                    population = non_dominated_population(population)
                for i in range(len(population)):
                    obj = [abs(x) for x in population[i].objectives]
                    population[i].objectives = obj

                if reference_point:
                    self.reference_point = reference_point
                    self.figure.update(population, reference_point)
                else:
                    self.figure.update(population)

                self.figure.ax.set_title(
                    'Eval: {}'.format(evaluations), fontsize=13)


class PrintObjectivesStatObserver(Observer):

    def __init__(self, frequency: float = 1.0) -> None:
        """ Show the number of evaluations, best fitness and computing time.

        :param frequency: Display frequency. """
        self.display_frequency = frequency
        self.first = True
        self.stats_list = []

    def fitness_statistics(self, solutions, obj_directions):
        """Return the basic statistics of the population's fitness values.       
        Arguments:roblem = kwargs['PROBLEM']
        """

        stats = {}
        first = solutions[0].objectives
        n = len(first)

        for i in range(n):
            direction = obj_directions[i]*-1
            f = [p.objectives[i]*direction for p in solutions]

            if direction == 1:  # minimizing
                worst_fit = max(f)
                best_fit = min(f)
            else:
                worst_fit = min(f)
                best_fit = max(f)

            med_fit = np.median(f)
            avg_fit = np.mean(f)
            std_fit = np.std(f)
            stats['obj_{}'.format(i)] = {'best': best_fit, 'worst': worst_fit,
                                         'mean': avg_fit, 'median': med_fit, 'std': std_fit}
        return stats

    def collect_evolution_metrics(self, population, generation):
        """Collect metrics that can only be captured during evolution"""
        evolution_stats = {
            'generation': generation,
            'timestamp': time.time(),  # Capture exact timing
        }

        try:
            # 1. Population size variance (NSGA-III doesn't always maintain exact size)
            evolution_stats['actual_population_size'] = len(population)
            evolution_stats['expected_population_size'] = self.population_size
            evolution_stats['size_variance'] = len(
                population) - self.population_size

            # 2. Objective statistics (fitness landscape)
            if population and hasattr(population[0], 'objectives'):
                objectives_matrix = [
                    ind.objectives for ind in population if hasattr(ind, 'objectives')]
                if objectives_matrix:
                    import numpy as np
                    obj_array = np.array(objectives_matrix)
                    evolution_stats['objectives_mean'] = np.mean(
                        obj_array, axis=0).tolist()
                    evolution_stats['objectives_std'] = np.std(
                        obj_array, axis=0).tolist()
                    evolution_stats['objectives_min'] = np.min(
                        obj_array, axis=0).tolist()
                    evolution_stats['objectives_max'] = np.max(
                        obj_array, axis=0).tolist()

                    # Count evaluation failures (10000 scores indicate docking failures)
                    failures = np.sum(obj_array == 10000, axis=0).tolist()
                    evolution_stats['evaluation_failures'] = failures
                    evolution_stats['failure_rate'] = [
                        f/len(population) for f in failures]

                    # 3. Pareto Front Analysis (critical for multi-objective molecular optimization)
                    pareto_metrics = self.compute_pareto_front_metrics(
                        obj_array, generation)
                    evolution_stats.update(pareto_metrics)

                    # 4. Molecular Diversity Metrics (can't be reconstructed from final populations)
                    if self.model:
                        diversity_metrics = self.compute_molecular_diversity_metrics(
                            population, generation)
                        evolution_stats.update(diversity_metrics)

            # 5. Generation transition tracking
            evolution_stats['total_individuals_seen'] = len(
                self.evaluated_individuals)

        except Exception as e:
            evolution_stats['error'] = str(e)

        return evolution_stats

    def compute_pareto_front_metrics(self, objectives_matrix, generation):
        """Compute Pareto front metrics critical for molecular multi-objective optimization"""
        import numpy as np

        pareto_stats = {}

        try:
            # 1. Pareto Front Identification (using simple dominance for efficiency)
            pareto_front_indices = self.identify_pareto_front(
                objectives_matrix)
            pareto_solutions = objectives_matrix[pareto_front_indices]

            pareto_stats['pareto_front_size'] = len(pareto_front_indices)
            pareto_stats['pareto_front_ratio'] = len(
                pareto_front_indices) / len(objectives_matrix)

            # 2. Hypervolume approximation (critical for convergence analysis)
            # Use reference point as worst values + margin
            ref_point = np.max(objectives_matrix, axis=0) * 1.1
            pareto_stats['reference_point'] = ref_point.tolist()

            # Simple hypervolume approximation (exact calculation too expensive during evolution)
            if len(pareto_solutions) > 0:
                # Volume of bounding box of Pareto front
                pareto_min = np.min(pareto_solutions, axis=0)
                pareto_max = np.max(pareto_solutions, axis=0)
                pareto_stats['pareto_front_volume'] = np.prod(
                    pareto_max - pareto_min) if np.all(pareto_max > pareto_min) else 0.0

                # Spread of Pareto front (diversity measure)
                pareto_stats['pareto_front_spread'] = np.mean(
                    pareto_max - pareto_min)
                pareto_stats['pareto_front_range'] = (
                    pareto_max - pareto_min).tolist()

            # 3. Objective Space Coverage (how well we explore the trade-offs)
            obj_ranges = np.max(objectives_matrix, axis=0) - \
                np.min(objectives_matrix, axis=0)
            pareto_stats['objective_space_coverage'] = obj_ranges.tolist()

            # 4. Convergence Indicator (distance to ideal point)
            # Best value for each objective
            ideal_point = np.min(objectives_matrix, axis=0)
            distances_to_ideal = [np.linalg.norm(
                obj - ideal_point) for obj in objectives_matrix]
            pareto_stats['mean_distance_to_ideal'] = np.mean(
                distances_to_ideal)
            pareto_stats['min_distance_to_ideal'] = np.min(distances_to_ideal)
            pareto_stats['ideal_point'] = ideal_point.tolist()

        except Exception as e:
            pareto_stats['pareto_error'] = str(e)

        return pareto_stats

    def identify_pareto_front(self, objectives_matrix):
        """Simple Pareto front identification for molecular objectives"""
        import numpy as np

        # Assuming minimization for all objectives (typical for molecular optimization)
        pareto_front = []

        for i, candidate in enumerate(objectives_matrix):
            is_dominated = False
            for j, other in enumerate(objectives_matrix):
                if i != j:
                    # Check if 'other' dominates 'candidate'
                    if np.all(other <= candidate) and np.any(other < candidate):
                        is_dominated = True
                        break
            if not is_dominated:
                pareto_front.append(i)

        return np.array(pareto_front)

    def compute_molecular_diversity_metrics(self, population, generation):
        """Compute molecular diversity metrics that change during evolution"""
        diversity_stats = {}

        try:
            # Decode SMILES from population for diversity analysis
            smiles_list = []
            for individual in population:
                if hasattr(individual, 'variables'):
                    try:
                        # Decode latent vector to SMILES
                        decoded = self.model.decode([individual.variables])
                        if decoded and len(decoded) > 0:
                            smiles_list.append(decoded[0])
                    except Exception:
                        continue

            if smiles_list:
                # 1. Structural diversity (Tanimoto-based)
                diversity_stats['unique_molecules'] = len(set(smiles_list))
                diversity_stats['molecular_uniqueness'] = len(
                    set(smiles_list)) / len(smiles_list)

                # 2. Chemical space exploration (can't be reconstructed from final population)
                diversity_stats['population_chemical_diversity'] = self.calculate_population_diversity(
                    smiles_list)

                # 3. Scaffold diversity (molecular frameworks)
                diversity_stats['scaffold_diversity'] = self.calculate_scaffold_diversity(
                    smiles_list)

        except Exception as e:
            diversity_stats['diversity_error'] = str(e)

        return diversity_stats

    def calculate_population_diversity(self, smiles_list):
        """Calculate average pairwise Tanimoto distance"""
        try:
            from rdkit import Chem
            from rdkit.Chem import DataStructs
            from rdkit import DataStructs

            # Generate fingerprints
            fps = []
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    fp = Chem.RDKFingerprint(mol)
                    fps.append(fp)

            if len(fps) < 2:
                return 0.0

            # Calculate average pairwise distance
            distances = []
            for i in range(len(fps)):
                for j in range(i+1, len(fps)):
                    similarity = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                    distances.append(1.0 - similarity)  # Convert to distance

            return sum(distances) / len(distances) if distances else 0.0

        except Exception:
            return -1.0  # Error indicator

    def calculate_scaffold_diversity(self, smiles_list):
        """Calculate scaffold (molecular framework) diversity"""
        try:
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold

            scaffolds = set()
            valid_molecules = 0

            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    valid_molecules += 1
                    try:
                        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
                        if scaffold:
                            scaffold_smi = Chem.MolToSmiles(scaffold)
                            scaffolds.add(scaffold_smi)
                    except Exception:
                        continue

            return len(scaffolds) / valid_molecules if valid_molecules > 0 else 0.0

        except Exception:
            return -1.0  # Error indicator

    def store_pareto_front_molecules(self, population, generation):
        """Store actual Pareto optimal molecules with their properties"""
        try:
            if not population or not hasattr(population[0], 'objectives'):
                return

            # Get objectives matrix
            objectives_matrix = np.array(
                [ind.objectives for ind in population if hasattr(ind, 'objectives')])
            if len(objectives_matrix) == 0:
                return

            # Identify Pareto front
            pareto_indices = self.identify_pareto_front(objectives_matrix)

            # Store Pareto optimal molecules with full context
            pareto_molecules = []
            for idx in pareto_indices:
                individual = population[idx]
                molecule_data = {
                    'generation': generation,
                    'individual_index': idx,
                    'objectives': individual.objectives.copy() if hasattr(individual, 'objectives') else None,
                    'variables': individual.variables.copy() if hasattr(individual, 'variables') else None,
                    'timestamp': time.time()
                }

                # Decode SMILES if model available
                if self.model and hasattr(individual, 'variables'):
                    try:
                        decoded = self.model.decode([individual.variables])
                        molecule_data['smiles'] = decoded[0] if decoded and len(
                            decoded) > 0 else None
                    except Exception:
                        molecule_data['smiles'] = None

                pareto_molecules.append(molecule_data)

            # Store in history
            pareto_entry = {
                'generation': generation,
                'pareto_front_size': len(pareto_molecules),
                'total_population': len(population),
                'pareto_molecules': pareto_molecules,
                'timestamp': time.time()
            }

            self.pareto_front_history.append(pareto_entry)

        except Exception as e:
            # Store error info but don't crash
            error_entry = {
                'generation': generation,
                'error': str(e),
                'timestamp': time.time()
            }
            self.pareto_front_history.append(error_entry)

    def stats_to_str(self, stats, evaluations, title=False):
        if title:
            title = "Eval(s)|"
        values = " {0:>6}|".format(evaluations)

        for key in stats:
            s = stats[key]
            if title:
                title = title + "     Worst      Best    Median   Average   Std Dev|"
            values = values + "  {0:.6f}  {1:.6f}  {2:.6f}  {3:.6f}  {4:.6f}|".format(s['worst'],
                                                                                      s['best'],
                                                                                      s['median'],
                                                                                      s['mean'],
                                                                                      s['std'])
        if title:
            return title+"\n"+values
        else:
            return values

    def update(self, *args, **kwargs):
        evaluations = kwargs['EVALUATIONS']
        solutions = kwargs['SOLUTIONS']
        obj_directions = kwargs['PROBLEM'].obj_directions
        if (evaluations % self.display_frequency) == 0 and solutions:
            if type(solutions) == list:
                stats = self.fitness_statistics(solutions, obj_directions)
                message = self.stats_to_str(stats, evaluations, self.first)
                self.stats_list.append(stats)
                self.first = False
            else:
                fitness = solutions.objectives
                res = abs(fitness[0])
                message = 'Evaluations: {}\tFitness: {}'.format(
                    evaluations, res)
            print(message)


class PopulationObserver(Observer):
    def __init__(self, population_size, model=None):
        self.population_size = population_size
        self.evaluated_individuals = []
        self.generation_metadata = []
        self.model = model  # model for decoding

        # Store generation/evaluation info separately since JMetal solutions don't preserve attributes
        # List of (generation, evaluations) tuples for each individual
        self.individual_metadata = []

        # Track evolution-critical data that can't be reconstructed later
        self.evolution_timeline = []  # Track population changes over time
        self.evaluation_failures = {}  # Track which evaluations failed and when
        self.pareto_front_history = []  # Track Pareto optimal molecules per generation
        self.molecular_diversity_history = []  # Track diversity evolution

    def update(self, *args, **kwargs):
        population = kwargs.get('SOLUTIONS', [])
        evaluations = kwargs.get('EVALUATIONS', 0)
        generation = evaluations // max(1, self.population_size)

        # Debug: Check if update is being called (disabled for production)
        # print(f"PopulationObserver.update() called: population={len(population)}, evaluations={evaluations}, generation={generation}")

        # Track population evolution timeline (critical for publication analysis)
        timeline_entry = {
            'generation': generation,
            'evaluations': evaluations,
            'timestamp': time.time(),
            'population_size': len(population),
            'expected_size': self.population_size,
            'size_deviation': len(population) - self.population_size
        }
        self.evolution_timeline.append(timeline_entry)

        for i, individual in enumerate(population):
            # Make a deep copy to preserve the solution state
            individual_copy = copy.deepcopy(individual)

            # Store generation/evaluation metadata separately (more reliable than solution attributes)
            self.individual_metadata.append((generation, evaluations))

            # Still try to set attributes as backup, but don't rely on them
            if not hasattr(individual_copy, 'attributes') or individual_copy.attributes is None:
                individual_copy.attributes = {}
            individual_copy.attributes['generation'] = generation
            individual_copy.attributes['evaluations'] = evaluations

            # Track evaluation failures in real-time (for publication analysis)
            if hasattr(individual_copy, 'objectives') and individual_copy.objectives:
                for obj_idx, obj_val in enumerate(individual_copy.objectives):
                    if obj_val >= 10000:  # Docking failure indicator
                        failure_key = f"gen_{generation}_eval_{evaluations}_ind_{i}_obj_{obj_idx}"
                        self.evaluation_failures[failure_key] = {
                            'generation': generation,
                            'individual_index': i,
                            'objective_index': obj_idx,
                            'objective_value': obj_val,
                            'timestamp': time.time()
                        }

            self.evaluated_individuals.append(individual_copy)

        # Store Pareto front molecules after processing all individuals
        self.store_pareto_front_molecules(population, generation)

        # collect enhanced generation stats if model provided
        if self.model:
            try:
                gen_stats = self.collect_generation_stats(
                    population, generation)
                # Add evolution-specific metrics that can't be reconstructed later
                gen_stats.update(self.collect_evolution_metrics(
                    population, generation))
            except Exception:
                gen_stats = {'generation': generation,
                             'evaluations': evaluations, 'population_size': len(population)}
        else:
            gen_stats = {'generation': generation,
                         'evaluations': evaluations, 'population_size': len(population)}

        self.generation_metadata.append(gen_stats)

    def collect_generation_stats(self, population, generation):
        """Lightweight, safe generation stats. Avoid heavy ops here."""
        import numpy as np
        from rdkit import Chem
        molecules = []
        decoded_success = 0
        for ind in population:
            try:
                latent = ind.variables
                # model.decode may accept list/array - adapt if needed
                decoded = self.model.decode([latent])
                mol_str = decoded[0] if isinstance(
                    decoded, (list, tuple)) else decoded
                molecules.append(mol_str)
                decoded_success += 1
            except Exception:
                molecules.append(None)

        # fitness stats
        fitness_arr = None
        try:
            fitness_arr = np.array([ind.objectives for ind in population])
        except Exception:
            fitness_arr = None

        stats = {
            'generation': generation,
            'decoded_success': int(decoded_success),
            'population_size': len(population),
            'molecular_stats': {
                'valid_fraction': None,
                'unique_fraction': None
            },
            'fitness_stats': None
        }

        # compute validity + uniqueness if possible
        try:
            valid = [1 if (m is not None and Chem.MolFromSmiles(
                m if not m.startswith('[') else m)) else 0 for m in molecules]
            if len(valid):
                stats['molecular_stats']['valid_fraction'] = float(
                    sum(valid)) / len(valid)
            uniques = len(set([m for m in molecules if m])) if molecules else 0
            stats['molecular_stats']['unique_fraction'] = (
                uniques / len([m for m in molecules if m])) if len([m for m in molecules if m]) else None
        except Exception:
            pass

        # fitness distribution
        try:
            if fitness_arr is not None:
                stats['fitness_stats'] = {
                    'mean': np.mean(fitness_arr, axis=0).tolist(),
                    'std': np.std(fitness_arr, axis=0).tolist(),
                    'min': np.min(fitness_arr, axis=0).tolist(),
                    'max': np.max(fitness_arr, axis=0).tolist()
                }
        except Exception:
            pass

        return stats

    def identify_pareto_front(self, objectives_matrix):
        """Simple Pareto front identification for molecular objectives"""
        import numpy as np

        # Assuming minimization for all objectives (typical for molecular optimization)
        pareto_front = []

        for i, candidate in enumerate(objectives_matrix):
            is_dominated = False
            for j, other in enumerate(objectives_matrix):
                if i != j:
                    # Check if 'other' dominates 'candidate'
                    if np.all(other <= candidate) and np.any(other < candidate):
                        is_dominated = True
                        break
            if not is_dominated:
                pareto_front.append(i)

        return np.array(pareto_front)

    def store_pareto_front_molecules(self, population, generation):
        """Store actual Pareto optimal molecules with their properties"""
        try:
            if not population or not hasattr(population[0], 'objectives'):
                return

            # Get objectives matrix
            objectives_matrix = np.array(
                [ind.objectives for ind in population if hasattr(ind, 'objectives')])
            if len(objectives_matrix) == 0:
                return

            # Identify Pareto front
            pareto_indices = self.identify_pareto_front(objectives_matrix)

            # Store Pareto optimal molecules with full context
            pareto_molecules = []
            for idx in pareto_indices:
                individual = population[idx]
                molecule_data = {
                    'generation': generation,
                    'individual_index': idx,
                    'objectives': individual.objectives.copy() if hasattr(individual, 'objectives') else None,
                    'variables': individual.variables.copy() if hasattr(individual, 'variables') else None,
                    'timestamp': time.time()
                }

                # Decode SMILES if model available
                if self.model and hasattr(individual, 'variables'):
                    try:
                        decoded = self.model.decode([individual.variables])
                        molecule_data['smiles'] = decoded[0] if decoded and len(
                            decoded) > 0 else None
                    except Exception:
                        molecule_data['smiles'] = None

                pareto_molecules.append(molecule_data)

            # Store in history
            pareto_entry = {
                'generation': generation,
                'pareto_front_size': len(pareto_molecules),
                'total_population': len(population),
                'pareto_molecules': pareto_molecules,
                'timestamp': time.time()
            }

            self.pareto_front_history.append(pareto_entry)

        except Exception as e:
            # Store error info but don't crash
            error_entry = {
                'generation': generation,
                'error': str(e),
                'timestamp': time.time()
            }
            self.pareto_front_history.append(error_entry)
