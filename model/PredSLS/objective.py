from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class SLS_Obj_LQ:
    Q_sqrt: np.ndarray | None = None
    R_sqrt: np.ndarray | None = None

    def addObjectiveValue(self, sls, objective_value):
        system, phi = sls._system_model, sls.responses
        C = system._C1 if self.Q_sqrt is None else self.Q_sqrt
        D = system._D12 if self.R_sqrt is None else self.R_sqrt
        if phi.x_hat is None:
            last = phi.columns[-1].ravel()
            x, u = phi.x[:, last], phi.u[:, last]
        else:
            x, u = phi.x + phi.x_hat, phi.u + phi.u_hat
        self._objective_expression = cp.sum_squares(C @ x) + cp.sum_squares(D @ u)
        return objective_value + self._objective_expression

    def getObjectiveValue(self):
        return self._objective_expression.value


SLS_Obj_LQ_Dist = SLS_Obj_LQ


def trajectory_cost(xs, us, Q, R):
    x = np.asarray(xs).reshape(len(xs), -1)
    u = np.asarray(us).reshape(len(us), -1)
    return float(np.sum((x @ Q) * x) + np.sum((u @ R) * u))


@dataclass
class LQC:
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray | None = None
    R: np.ndarray | None = None

    def ObjectiveValue(self, alg=None, us=None, xs=None):
        Q = alg._system_model._C1 if self.Q is None else self.Q
        R = alg._system_model._D12 if self.R is None else self.R
        return np.array([[trajectory_cost(xs, us, Q, R)]])
