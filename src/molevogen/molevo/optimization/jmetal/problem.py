""" JMetal Problems 
"""
from jmetal.core.solution import Solution, IntegerSolution
from jmetal.core.problem import Problem
from molevogen.molevo.optimization.ea import SolutionInterface, dominance_test
import random
import warnings
from typing import List


class chemiSolution(Solution[float], SolutionInterface):
    """ Class representing a KO solution """

    def __init__(self, lower_bound: float, upper_bound: float, number_of_variables: int, number_of_objectives: int):
        super(chemiSolution, self).__init__(number_of_variables,
                                            number_of_objectives)
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self._variables: List[float] = [0.0] * number_of_variables

    @property
    def variables(self) -> List[float]:
        return self._variables

    @variables.setter
    def variables(self, values: List[float]) -> None:
        self._variables = list(values)

    def __eq__(self, solution) -> bool:
        if isinstance(solution, self.__class__):
            return sorted(self.variables) == sorted(solution.variables)
        return False

    # JMetal consideres all problems as minimization
    # Based on pareto dominance

    def __gt__(self, solution) -> bool:
        if isinstance(solution, self.__class__):
            return dominance_test(self, solution, maximize=False) == 1
        return False

    def __lt__(self, solution) -> bool:
        if isinstance(solution, self.__class__):
            return dominance_test(self, solution, maximize=False) == -1
        return False

    def __ge__(self, solution) -> bool:
        if isinstance(solution, self.__class__):
            return dominance_test(self, solution, maximize=False) != -1
        return False

    def __le__(self, solution) -> bool:
        if isinstance(solution, self.__class__):
            return dominance_test(self, solution, maximize=False) != 1
        return False

    def __copy__(self):
        new_solution = chemiSolution(
            self.lower_bound,
            self.upper_bound,
            self.number_of_variables,
            self.number_of_objectives)
        new_solution.objectives = self.objectives[:]
        new_solution.variables = self.variables[:]
        new_solution.constraints = self.constraints[:]
        new_solution.attributes = self.attributes.copy()

        return new_solution

    def get_representation(self):
        """
        Returns a list representation of the candidate 
        """
        return self.variables

    def get_fitness(self):
        """
        Returns the candidate fitness list
        """
        return self.objectives

    def __str__(self):
        return " ".join(map(str, self.variables))

    def get_total_number_of_constraints(self) -> int:
        return len(self.constraints)

    def get_total_number_of_objectives(self) -> int:
        return self.number_of_objectives


class JMetalProblem(Problem[chemiSolution]):

    def __init__(self, problem, batched=True):
        self.problem = problem
        # self.number_of_objectives = len(self.problem.fevaluation)
        self.obj_directions = []
        self.obj_labels = []
        self.batched = batched
        # Track ALL evaluated solutions (before selection) so none are lost
        self.all_evaluated_solutions = []
        self.all_evaluated_metadata = []  # list of (evaluation_count,)
        self._evaluation_count = 0
        for f in self.problem.fevaluation:
            print('f:', f)
            self.obj_labels.append(str(f))
            if f.maximize:
                self.obj_directions.append(self.MAXIMIZE)
            else:
                self.obj_directions.append(self.MINIMIZE)

    def create_solution(self) -> chemiSolution:
        solution = self.problem.generator(random, None)
        new_solution = chemiSolution(
            self.problem.bounder.lower_bound,
            self.problem.bounder.upper_bound,
            len(solution),
            self.problem.number_of_objectives)
        new_solution.variables = list(solution)
        return new_solution

    def get_constraints(self, solution):
        return self.problem.decode(solution.variables)

    def evaluate_single(self, solution: chemiSolution) -> chemiSolution:
        candidate = solution.variables
        p = self.problem.evaluate_solution(candidate, self.batched)

        # Get component scores from AggregatedSum if available (SO mode)
        component_scores = getattr(self.problem, '_last_component_scores', None)

        for i, original_score in enumerate(p):
            # JMetalPy only deals with minimization problems
            if self.obj_directions[i] == self.MAXIMIZE:
                solution.objectives[i] = -1 * original_score
            else:
                solution.objectives[i] = original_score

        # Store individual component scores on solution (SO with AggregatedSum)
        if component_scores is not None:
            if not hasattr(solution, 'attributes') or solution.attributes is None:
                solution.attributes = {}
            solution.attributes['component_scores'] = list(component_scores[0])

        # Capture every evaluated solution before selection can drop it
        import copy
        self._evaluation_count += 1
        self.all_evaluated_solutions.append(copy.deepcopy(solution))
        self.all_evaluated_metadata.append((self._evaluation_count,))

        return solution

    def evaluate_batch(self, solution_list: List[chemiSolution]) -> List[chemiSolution]:

        listLatent = [solut.variables for solut in solution_list]
        listScores = self.problem.evaluate_solution(listLatent, self.batched)

        # Get component scores from AggregatedSum if available (SO mode)
        component_scores = getattr(self.problem, '_last_component_scores', None)

        for i, solution in enumerate(solution_list):
            for j, score in enumerate(listScores[i]):
                # JMetalPy only deals with minimization problems
                if self.obj_directions[j] == self.MAXIMIZE:
                    solution.objectives[j] = -1 * score
                else:
                    solution.objectives[j] = score

            # Store individual component scores on solution (SO with AggregatedSum)
            if component_scores is not None and i < len(component_scores):
                if not hasattr(solution, 'attributes') or solution.attributes is None:
                    solution.attributes = {}
                solution.attributes['component_scores'] = list(component_scores[i])

        # Capture every evaluated solution before selection can drop it
        import copy
        for solution in solution_list:
            self._evaluation_count += 1
            self.all_evaluated_solutions.append(copy.deepcopy(solution))
            self.all_evaluated_metadata.append((self._evaluation_count,))

        return solution_list

    def evaluate(self, solution):
        if self.batched:
            result = self.evaluate_batch([solution])
            return result[0]
        return self.evaluate_single(solution)

    def name(self) -> str:
        return self.problem.name()

    def number_of_constraints(self) -> int:
        return 0  # Return the number of constraints, adjust if your problem has constraints

    def number_of_objectives(self) -> int:
        return len(self.problem.fevaluation)  # Return the number of objectives

    def number_of_variables(self) -> int:
        return self.problem.number_of_variables()
