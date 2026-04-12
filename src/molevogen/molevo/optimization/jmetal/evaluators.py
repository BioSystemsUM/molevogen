from typing import TypeVar, List
from jmetal.util.evaluator import Evaluator
from jmetal.core.problem import Problem


S = TypeVar('S')


class BatchEvaluator(Evaluator):

    def evaluate(self, solution_list: List[S], problem: Problem) -> List[S]:
        # True batch evaluation: send all solutions at once
        if hasattr(problem, 'evaluate_batch') and getattr(problem, 'batched', False):
            return problem.evaluate_batch(solution_list)

        # Fallback: evaluate one by one
        for solution in solution_list:
            problem.evaluate(solution)

        return solution_list
    