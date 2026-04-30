from typing import Any, cast

from jmetal.algorithm.singleobjective import SimulatedAnnealing
from jmetal.algorithm.multiobjective import NSGAII, SPEA2, GDE3
from jmetal.algorithm.multiobjective.nsgaiii import NSGAIII
from jmetal.algorithm.multiobjective.nsgaiii import UniformReferenceDirectionFactory
from jmetal.util.termination_criterion import StoppingByEvaluations
from jmetal.operator.selection import (
    BinaryTournamentSelection,
    BinaryTournament2Selection,
    RandomSelection,
    NaryRandomSolutionSelection,
    RouletteWheelSelection,
    BestSolutionSelection,
)

from molevogen.molevo.utils.constants import EAConstants
from molevogen.molevo.optimization.ea import AbstractEA

from .problem import JMetalProblem
from .observers import PrintObjectivesStatObserver, VisualizerObserver, PopulationObserver
from jmetal.operator.mutation import (
    PolynomialMutation,
    UniformMutation,
    NonUniformMutation,
    LevyFlightMutation,
    SimpleRandomMutation,
)
from .operators import (
    OnePointCrossover,
    TwoPointCrossover,
    SingleMutation,
    GaussianMutation,
    MutationContainer,
)
from .generators import presetGenerator
from .evaluators import BatchEvaluator
from .terminators import StoppingByEvaluationsAndQuality
from .algorithms import mGeneticAlgorithm as GeneticAlgorithm

# SOEA alternatives
soea_map = {"GA": GeneticAlgorithm, "SA": SimulatedAnnealing}
# MOEA alternatives
moea_map = {"NSGAII": NSGAII, "SPEA2": SPEA2, "NSGAIII": NSGAIII, "GDE3": GDE3}

# Operator registries
_CROSSOVER_MAP = {
    "OnePointCrossover": OnePointCrossover,
    "TwoPointCrossover": TwoPointCrossover,
}
_MUTATION_MAP = {
    # Custom (operators.py)
    "SingleMutation": SingleMutation,
    "GaussianMutation": GaussianMutation,
    # JMetal built-ins
    "PolynomialMutation": PolynomialMutation,
    "UniformMutation": UniformMutation,
    "NonUniformMutation": NonUniformMutation,
    "LevyFlightMutation": LevyFlightMutation,
    "SimpleRandomMutation": SimpleRandomMutation,
}
_SELECTION_MAP = {
    "BinaryTournamentSelection": BinaryTournamentSelection,
    "BinaryTournament2Selection": BinaryTournament2Selection,
    "RandomSelection": RandomSelection,
    "NaryRandomSolutionSelection": NaryRandomSolutionSelection,
    "RouletteWheelSelection": RouletteWheelSelection,
    "BestSolutionSelection": BestSolutionSelection,
}


def _build_operators_from_config(configs: dict | None):
    """Build crossover, mutation, and selection operators from the 'operators' config block.

    Falls back to hardcoded defaults when the block or any sub-key is absent so that
    existing configs without an 'operators' section continue to work unchanged.

    Config schema (all keys optional)::

        operators:
          crossover:
            type: OnePointCrossover   # OnePointCrossover | TwoPointCrossover
            probability: 0.6
          mutation:
            probability: 0.75         # MutationContainer trigger probability
            operators:
              - type: SingleMutation
                probability: 1.0
              - type: GaussianMutation
                probability: 1.0
                rate: 0.1             # fraction of dims perturbed
                mean: 0.0             # noise center
                std: 1.0              # noise spread
              - type: PolynomialMutation
                probability: 0.01
                distribution_index: 20.0  # higher = smaller steps
              - type: UniformMutation
                probability: 0.01
                perturbation: 0.5         # max delta, scaled by variable range
              - type: NonUniformMutation
                probability: 0.01
                perturbation: 0.5         # initial max delta (decays over generations)
                max_iterations: 1000      # generation count for decay schedule
              - type: LevyFlightMutation
                probability: 0.01
                beta: 1.5                 # tail heaviness (1=Cauchy, 2=Gaussian)
                step_size: 0.01           # scale of the Lévy jump
              - type: SimpleRandomMutation
                probability: 0.01         # per-dim replacement probability
          selection:
            type: BinaryTournamentSelection  # SO only; ignored by NSGA-II/SPEA2/NSGA-III
    """
    op_cfg = configs.get("operators", {}) if configs else {}

    # --- Crossover ---
    cx_cfg = op_cfg.get("crossover", {})
    cx_type = cx_cfg.get("type", "OnePointCrossover")
    if cx_type not in _CROSSOVER_MAP:
        raise ValueError(f"Unknown crossover type '{cx_type}'. Valid: {list(_CROSSOVER_MAP)}")
    crossover = _CROSSOVER_MAP[cx_type](probability=cx_cfg.get("probability", 0.6))

    # --- Mutation ---
    mut_cfg = op_cfg.get("mutation", {})
    container_prob = mut_cfg.get("probability", 0.75)
    mut_ops_cfg = mut_cfg.get(
        "operators",
        [
            {"type": "SingleMutation", "probability": 1.0},
            {"type": "GaussianMutation", "probability": 1.0},
        ],
    )
    mutators = []
    for m in mut_ops_cfg:
        m_type = m.get("type", "SingleMutation")
        if m_type not in _MUTATION_MAP:
            raise ValueError(f"Unknown mutation type '{m_type}'. Valid: {list(_MUTATION_MAP)}")
        m_prob = m.get("probability", 1.0)
        if m_type == "GaussianMutation":
            mutators.append(
                GaussianMutation(
                    probability=m_prob,
                    gaussian_mutation_rate=m.get("rate", 0.1),
                    gaussian_mean=m.get("mean", 0.0),
                    gaussian_std=m.get("std", 1.0),
                )
            )
        elif m_type == "PolynomialMutation":
            mutators.append(
                PolynomialMutation(
                    probability=m_prob,
                    distribution_index=m.get("distribution_index", 20.0),
                )
            )
        elif m_type == "UniformMutation":
            mutators.append(
                UniformMutation(
                    probability=m_prob,
                    perturbation=m.get("perturbation", 0.5),
                )
            )
        elif m_type == "NonUniformMutation":
            mutators.append(
                NonUniformMutation(
                    probability=m_prob,
                    perturbation=m.get("perturbation", 0.5),
                    max_iterations=m.get("max_iterations", 1000),
                )
            )
        elif m_type == "LevyFlightMutation":
            mutators.append(
                LevyFlightMutation(
                    mutation_probability=m_prob,
                    beta=m.get("beta", 1.5),
                    step_size=m.get("step_size", 0.01),
                )
            )
        else:
            # SingleMutation, SimpleRandomMutation — only take probability
            mutators.append(_MUTATION_MAP[m_type](probability=m_prob))
    mutation = MutationContainer(container_prob, mutators=mutators)

    # --- Selection ---
    sel_cfg = op_cfg.get("selection", {})
    sel_type = sel_cfg.get("type", "BinaryTournamentSelection")
    if sel_type not in _SELECTION_MAP:
        raise ValueError(f"Unknown selection type '{sel_type}'. Valid: {list(_SELECTION_MAP)}")
    selection = _SELECTION_MAP[sel_type]()

    return crossover, mutation, selection


class EAWrapper(AbstractEA):
    """
    EA running helper for JMetal.


    :param problem: The optimization problem.
    :param initial_population: (list) The EA initial population.
    :param max_generations: (int) The number of iterations of the EA (stopping criteria).
    """

    def __init__(
        self,
        problem,
        initial_population=None,
        max_generations=EAConstants.MAX_GENERATIONS,
        mp=True,
        visualizer=False,
        algorithm=None,
        batched=True,
        configs=None,
        model=None,
    ):

        if initial_population is None:
            initial_population = []
        super(EAWrapper, self).__init__(
            problem,
            initial_population=initial_population,
            max_generations=max_generations,
            mp=mp,
            visualizer=visualizer,
        )
        self.algorithm_name = algorithm
        self.ea_problem = JMetalProblem(self.problem, batched=batched)
        self.crossover, self.mutation, self.selection = _build_operators_from_config(configs)
        self.configs = configs
        self.initial_population = presetGenerator(initial_population)
        self.population_evaluator = BatchEvaluator()
        self.population_size = len(initial_population)
        self.model = model
        self.evolution_stats = {
            "generations": [],
            "population_fitness": [],
            "best_fitness_per_gen": [],
            "pareto_fronts": [],
            "molecular_diversity": [],
            "population_stats": [],
        }

        for fEvalin in self.problem.fevaluation:
            if "Aggregated Sum" in fEvalin.method_str():
                if fEvalin.fevaluation[-1].method_str() == "similarity":
                    if self.configs is not None and "threshold" in self.configs:
                        self.termination_criterion = StoppingByEvaluationsAndQuality(
                            problem,
                            max_evaluations=self.max_generations * self.population_size,
                            expected_value=self.configs["threshold"],
                        )
                    else:
                        self.termination_criterion = StoppingByEvaluations(
                            max_evaluations=self.max_generations * self.population_size
                        )
                    break

            elif fEvalin.method_str() == "similarity":
                if self.configs is not None and "threshold" in self.configs:
                    self.termination_criterion = StoppingByEvaluationsAndQuality(
                        problem,
                        max_evaluations=self.max_generations * self.population_size,
                        expected_value=self.configs["threshold"],
                    )
                else:
                    self.termination_criterion = StoppingByEvaluations(
                        max_evaluations=self.max_generations * self.population_size
                    )
                break
        else:
            self.termination_criterion = StoppingByEvaluations(
                max_evaluations=self.max_generations * self.population_size
            )

    def run(self):
        """Override routing: if a MOEA is explicitly configured, always use _run_mo()
        even for single-objective problems (e.g. testing NSGA-II with 1 objective)."""
        if self.problem.fevaluation is None or len(self.problem.fevaluation) == 0:
            raise ValueError("At least one objective should be provided.")

        if self.algorithm_name in moea_map:
            # Explicit MOEA requested — honour it regardless of objective count
            final_pop, population_complete, stats, population_metadata = self._run_mo()
        elif self.problem.number_of_objectives == 1:
            final_pop, population_complete, stats, population_metadata = self._run_so()
        else:
            final_pop, population_complete, stats, population_metadata = self._run_mo()

        self.final_population = self._convertPopulation(final_pop)
        self.population_complete = (
            self._convertPopulation(population_complete) if population_complete else None
        )
        return self.final_population, self.population_complete, stats, population_metadata

    def _run_so(self):
        """Runs a single objective EA optimization ()"""

        if self.algorithm_name == "SA":
            print("Running SA")
            # SA has no crossover; mutation must always fire (probability=1.0).
            # Override any user-configured value since SA requires it.
            if self.mutation.probability != 1.0:
                print(
                    f"SA: overriding mutation.probability "
                    f"({self.mutation.probability} → 1.0); SA requires mutation on every step."
                )
                self.mutation.probability = 1.0
            algorithm = SimulatedAnnealing(
                problem=self.ea_problem,
                mutation=self.mutation,
                termination_criterion=self.termination_criterion,
            )
        else:
            print("Running GA")
            algorithm = GeneticAlgorithm(
                problem=self.ea_problem,
                population_size=self.population_size,
                offspring_population_size=self.population_size,
                mutation=self.mutation,
                crossover=self.crossover,
                selection=self.selection,
                termination_criterion=self.termination_criterion,
                population_generator=self.initial_population,
                population_evaluator=self.population_evaluator,
            )

        # Add observers for stats collection
        population_observer = PopulationObserver(self.population_size, model=self.model)
        stats_observer = PrintObjectivesStatObserver()

        # Store reference for later access to evolution data
        self.population_observer = population_observer

        algorithm.observable.register(observer=stats_observer)
        algorithm.observable.register(observer=population_observer)

        algorithm.run()

        final_pop = algorithm.solutions
        result_stats = getattr(stats_observer, "stats_list", None)
        # Use problem-level tracking (captures ALL evaluated solutions before selection)
        population_complete = self.ea_problem.all_evaluated_solutions or getattr(
            population_observer, "evaluated_individuals", None
        )
        population_metadata = (
            [
                ((eval_count - 1) // max(1, self.population_size), eval_count)
                for (eval_count,) in self.ea_problem.all_evaluated_metadata
            ]
            if self.ea_problem.all_evaluated_metadata
            else getattr(population_observer, "individual_metadata", None)
        )

        # single-objective: return consistent tuple (final_pop, population_complete, stats, metadata)
        return final_pop, population_complete, result_stats, population_metadata

    def _run_mo(self):
        """Runs a multi objective EA optimization"""
        if self.algorithm_name and self.algorithm_name in moea_map.keys():
            f = moea_map[self.algorithm_name]
        else:
            if self.ea_problem.number_of_objectives() > 2:
                self.algorithm_name = "NSGAIII"
                f = moea_map[self.algorithm_name]
            else:
                self.algorithm_name = "SPEA2"
                f = moea_map["SPEA2"]

        print(f"Running {self.algorithm_name}")
        if self.algorithm_name == "NSGAIII":
            algorithm = NSGAIII(
                problem=self.ea_problem,
                population_size=self.population_size,
                mutation=self.mutation,
                crossover=self.crossover,
                termination_criterion=self.termination_criterion,
                reference_directions=UniformReferenceDirectionFactory(
                    self.ea_problem.number_of_objectives(), n_points=self.population_size - 1
                ),
                population_generator=self.initial_population,
                population_evaluator=self.population_evaluator,
            )
        elif self.algorithm_name == "GDE3":
            algorithm = f(
                problem=self.ea_problem,
                population_size=self.population_size,
                cr=0.5,
                f=0.5,
                termination_criterion=self.termination_criterion,
                population_generator=self.initial_population,
                population_evaluator=self.population_evaluator,
            )
        else:
            algorithm = f(
                problem=self.ea_problem,
                population_size=self.population_size,
                offspring_population_size=self.population_size,
                mutation=self.mutation,
                crossover=self.crossover,
                termination_criterion=self.termination_criterion,
                population_generator=self.initial_population,
                population_evaluator=self.population_evaluator,
            )

        # Store observer references
        population_observer = PopulationObserver(self.population_size, model=self.model)
        stats_observer = PrintObjectivesStatObserver()

        # Store reference for later access to evolution data
        self.population_observer = population_observer

        if self.visualizer:
            algorithm.observable.register(observer=VisualizerObserver())
        algorithm.observable.register(observer=stats_observer)
        algorithm.observable.register(observer=population_observer)

        algorithm.run()

        final_pop = algorithm.solutions
        result_stats = getattr(stats_observer, "stats_list", None)
        # Use problem-level tracking (captures ALL evaluated solutions before selection)
        population_complete = self.ea_problem.all_evaluated_solutions or getattr(
            population_observer, "evaluated_individuals", None
        )
        population_metadata = (
            [
                ((eval_count - 1) // max(1, self.population_size), eval_count)
                for (eval_count,) in self.ea_problem.all_evaluated_metadata
            ]
            if self.ea_problem.all_evaluated_metadata
            else getattr(population_observer, "individual_metadata", None)
        )

        return final_pop, population_complete, result_stats, population_metadata

    def _convertPopulation(self, population):
        p = []
        from molevogen.molevo.optimization.ea import Solution as ProblemSolution

        for i in range(len(population)):
            # Corrects fitness values for maximization problems
            # TODO: verify each objective individualy
            if self.problem.is_maximization:
                obj = [abs(x) for x in population[i].objectives]
            else:
                obj = [x for x in population[i].objectives]
            val = population[i].variables[:]
            # const = self.problem.decode(val)
            solution = ProblemSolution(val, obj)
            # Preserve attributes (e.g. component_scores from AggregatedSum SO mode)
            source_attrs = getattr(population[i], "attributes", None)
            if source_attrs:
                solution_any = cast(Any, solution)
                if not hasattr(solution_any, "attributes"):
                    solution_any.attributes = {}
                solution_any.attributes.update(source_attrs)
            p.append(solution)
        return p
