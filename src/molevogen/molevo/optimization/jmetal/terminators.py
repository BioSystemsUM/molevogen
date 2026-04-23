from jmetal.util.termination_criterion import TerminationCriterion
from molevogen.molevo.optimization.problem import chemicalProblem
import numpy as np
import torch
from rdkit import Chem


class StoppingByEvaluationsAndQuality(TerminationCriterion):
    def __init__(self, problem: chemicalProblem, max_evaluations: int, expected_value: float):
        super(StoppingByEvaluationsAndQuality, self).__init__()
        self.problem = problem
        self.max_evaluations = max_evaluations
        self.expected_value = expected_value
        self.evaluations = 0
        self.value = 0.0
        self.checkPoints = [max_evaluations, max_evaluations * 2, max_evaluations * 5]

    def update(self, *args, **kwargs):
        self.evaluations = kwargs["EVALUATIONS"]
        solutions = kwargs["SOLUTIONS"]

        if solutions and self.evaluations in self.checkPoints:
            if "Aggregated Sum" in self.problem.fevaluation[0].method_str():
                if self.problem.gen_model is None:
                    self.problem.instanciate()
                assert self.problem.gen_model is not None
                listLatent = [s.variables for s in solutions]
                device = "cuda" if torch.cuda.is_available() else "cpu"
                c = torch.from_numpy(np.asarray(listLatent)).float().to(device)
                listSMILES = self.problem.gen_model.generateMols(
                    latents=c, temperature=getattr(self.problem, "temperature", 0.5)
                )
                listMols = [Chem.MolFromSmiles(smi) for smi in listSMILES]
                evals = self.problem.fevaluation[0].fevaluation[-1](listMols, batched=True)

            else:
                evals = [solut.objectives[-1] * -1 for solut in solutions]

            evals = [ev / 100 for ev in evals]

            self.value = np.max(evals)

    @property
    def is_met(self):
        met = (self.value > self.expected_value) and (self.evaluations >= self.max_evaluations)
        met = met or (self.evaluations >= self.max_evaluations * 10)

        return met
