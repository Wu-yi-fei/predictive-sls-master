import cvxpy as cp
import numpy as np
from scipy.linalg import solve_discrete_are

from ..PredSLS.constraints import locality_masks


def _solve(cost, constraints):
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve()
    return problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)


class Distributed_SLS_Predictive_Decomp:
    def __init__(
        self,
        system_model=None,
        horizon=1,
        state_feedback=True,
        predictive=True,
        communication_speed=1,
        d_locality=2,
        agent=0,
        k=0,
        decompose=True,
    ):
        self._system_model = system_model
        self._horizon = horizon
        self._agent = agent
        self._k = k
        self._d = d_locality
        self.decompose = decompose

    def process(self):
        system, horizon, k = self._system_model, self._horizon, self._k
        A, B, C, D = system._A, system._B2, system._C1, system._D12
        n, m = B.shape
        if not 0 <= k < horizon or not 0 <= self._agent < n:
            raise ValueError("Invalid disturbance time or agent")
        outside_x, outside_u = (~mask[:, self._agent] for mask in locality_masks(A, B, self._d))
        impulse = np.eye(n)[:, self._agent]

        def trajectory(length, initial, time=0):
            x = cp.Variable((n, length + 1))
            u = cp.Variable((m, length))
            w = np.zeros((n, length + 1))
            w[:, time] = initial
            constraints = [x[:, 0] == w[:, 0], x[:, 1:] == A @ x[:, :-1] + B @ u + w[:, 1:]]
            if outside_x.any():
                constraints.append(x[outside_x, :] == 0)
            if outside_u.any():
                constraints.append(u[outside_u, :] == 0)
            return x, u, constraints

        def cost(x, u):
            return cp.sum_squares(C @ x[:, :-1]) + cp.sum_squares(D @ u)

        split = self.decompose and 0 < k < horizon - 1
        initial = np.zeros(n)
        if split:
            pre_x, pre_u, constraints = trajectory(k, impulse, k)
            P = solve_discrete_are(A, B, C, D)
            terminal = cp.quad_form(pre_x[:, -1], P)
            if not _solve(cost(pre_x, pre_u) + terminal, constraints):
                return None
            initial = pre_x.value[:, -1] - impulse

        length = horizon - k if split else horizon
        start = 0 if split else k
        x, u, constraints = trajectory(length, impulse, start)
        hx, hu, prediction = trajectory(length, initial)
        constraints += prediction + [x[:, -1] == 0, hx[:, -1] == 0]
        if start:
            constraints.append(u[:, :start] == 0)
        if not _solve(cost(x + hx, u + hu), constraints):
            return None

        responses = x.value[:, :-1], u.value, hx.value[:, :-1], hu.value
        if split:
            prefix = np.zeros((n, k)), np.zeros((m, k)), pre_x.value[:, :-1], pre_u.value
            responses = [np.hstack(pair) for pair in zip(prefix, responses)]
        return tuple(np.hsplit(response, horizon) for response in responses)
