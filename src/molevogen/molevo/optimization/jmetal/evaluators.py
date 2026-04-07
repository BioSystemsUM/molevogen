from typing import TypeVar, List
from jmetal.util.evaluator import Evaluator
from jmetal.core.problem import Problem


S = TypeVar('S')


class BatchEvaluator(Evaluator):

    def evaluate(self, solution_list: List[S], problem: Problem) -> List[S]:
        for solution in solution_list:
            problem.evaluate(solution)

        return solution_list
    