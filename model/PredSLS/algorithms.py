import numpy as np

from ..base_process import Algorithm
from ..controller_models import Predictive_SLS_StateFeedback_Controller, SLS_StateFeedback_Controller
from ..solver import Pred_SLS_Sol_CVX
from .constraints import Responses, response_constraints
from .objective import SLS_Obj_LQ


def _controller(system, horizon, x, u, x_hat=None, u_hat=None):
    cls = SLS_StateFeedback_Controller if x_hat is None else Predictive_SLS_StateFeedback_Controller
    controller = cls(system._n_x, system._n_u, horizon)
    controller._Phi_x, controller._Phi_u = x, u
    if x_hat is not None:
        controller._Phi_hat_x, controller._Phi_hat_u = x_hat, u_hat
    return controller


class Predictive_SLS(Algorithm):
    def __init__(
        self,
        system_model=None,
        FIR_horizon=1,
        state_feedback=True,
        predictive=True,
        solver=None,
        objective=None,
        communication_speed=1,
        d_locality=2,
    ):
        if not state_feedback:
            raise NotImplementedError("Only state feedback is supported")
        if not isinstance(FIR_horizon, int) or FIR_horizon < 1:
            raise ValueError("FIR_horizon must be a positive integer")
        super().__init__(system_model)
        self._fir_horizon = FIR_horizon
        self._predictive = predictive
        self._radius = max(d_locality - 1, 0)
        self._agent = None
        self.setSolver(solver)
        self.resetObj_Cons()
        if objective is not None:
            self.setObj_Cons(SLS_Obj_LQ() if objective == "H2" else objective)

    def setSolver(self, solver):
        self._solver = solver if solver is not None else Pred_SLS_Sol_CVX()

    def getSolver(self):
        return self._solver

    def get_SLS_Problem(self):
        return self._solver.get_SLS_Problem()

    def getOptimalObjectiveValue(self):
        return self._optimal_objective_value

    def resetObjectives(self):
        self._objectives = []
        self._optimal_objective_value = float("inf")

    def resetConstraints(self):
        self._constraints = []

    def resetObj_Cons(self):
        self.resetObjectives()
        self.resetConstraints()

    def addObj_Cons(self, item):
        items = self._constraints if hasattr(item, "addConstraints") else self._objectives
        items.append(item)
        return self

    def setObj_Cons(self, item):
        if hasattr(item, "addConstraints"):
            self.resetConstraints()
        else:
            self.resetObjectives()
        return self.addObj_Cons(item)

    def __lshift__(self, item):
        return self.setSystemModel(item) if hasattr(item, "_A") else self.setObj_Cons(item)

    __add__ = addObj_Cons

    def _solve(self):
        system = self._system_model
        if system is None:
            raise ValueError("A system is required for synthesis")
        if self._agent is not None and not 0 <= self._agent < system._n_x:
            raise ValueError("Invalid disturbance source")
        width = system._n_x if self._agent is None else 1
        phi = Responses.create(system, self._fir_horizon, width, self._predictive)
        self.responses = phi
        constraints = response_constraints(phi, system, self._radius, self._agent)
        cost = 0
        for objective in self._objectives or [SLS_Obj_LQ()]:
            cost = objective.addObjectiveValue(self, cost)
        for constraint in self._constraints:
            constraints = constraint.addConstraints(self, constraints)
            if hasattr(constraint, "addObjectiveValue"):
                cost = constraint.addObjectiveValue(self, cost)
        self._optimal_objective_value, _ = self._solver.solve(cost, constraints)
        x, u = phi.blocks(phi.x, pad=True), phi.blocks(phi.u, pad=True)
        if self._predictive:
            return x, u, phi.blocks(phi.x_hat), phi.blocks(phi.u_hat)
        return x, u, None, None

    def synthesizedControllerModel(self):
        return _controller(self._system_model, self._fir_horizon, *self._solve())


class Distributed_SLS_Predictive(Predictive_SLS):
    def __init__(
        self,
        system_model=None,
        FIR_horizon=1,
        state_feedback=True,
        predictive=True,
        solver=None,
        objective=None,
        d_locality=100,
        agent=0,
    ):
        super().__init__(system_model, FIR_horizon, state_feedback, predictive, solver, objective)
        self._radius = d_locality
        self._agent = agent

    def synthesizedControllerModel(self):
        x, u, x_hat, u_hat = self._solve()
        if self._predictive:
            return x, x_hat, u, u_hat, self._optimal_objective_value
        return x, u, self._optimal_objective_value


def synthesize(system, horizon, locality, predictive=True):
    columns = []
    for agent in range(system._n_x):
        problem = Distributed_SLS_Predictive(
            system, horizon, predictive=predictive, d_locality=locality, agent=agent
        )
        columns.append(problem._solve())
    blocks = [None if group[0] is None else np.concatenate(group, axis=2) for group in zip(*columns)]
    return _controller(system, horizon, *blocks)
