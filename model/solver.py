import cvxpy as cp


class Pred_SLS_Sol_CVX:
    def __init__(self, **options):
        self._sls_problem = None
        self.setOptions(**options)

    def setOptions(self, **options):
        self._options = options

    def get_SLS_Problem(self):
        return self._sls_problem

    def solve(self, objective_value, constraints):
        problem = cp.Problem(cp.Minimize(objective_value), constraints)
        self._sls_problem = problem
        problem.solve(**self._options)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"PredSLS synthesis failed ({problem.status})")
        return problem.value, problem.status
