from dataclasses import dataclass

import cvxpy as cp
import numpy as np


def locality_masks(A, B, d):
    if d < 0:
        raise ValueError("The communication radius must be nonnegative")
    graph = (A != 0) | np.eye(len(A), dtype=bool)
    states = np.linalg.matrix_power(graph, min(d, len(A) - 1))
    return states, (B.T != 0) @ states


@dataclass
class Responses:
    x: cp.Variable
    u: cp.Variable
    x_hat: cp.Variable | None
    u_hat: cp.Variable | None
    columns: np.ndarray

    @classmethod
    def create(cls, system, horizon, width, predictive):
        size = horizon * horizon * width
        columns = np.arange(size).reshape(horizon, horizon, width)
        x = cp.Variable((system._n_x, size))
        u = cp.Variable((system._n_u, size))
        return cls(
            x,
            u,
            cp.Variable(x.shape) if predictive else None,
            cp.Variable(u.shape) if predictive else None,
            columns,
        )

    def blocks(self, matrix, pad=False):
        h, _, width = self.columns.shape
        values = matrix.value.reshape(-1, h, h, width).transpose(1, 2, 0, 3)
        if pad:
            values = np.pad(values, ((1, 0), (1, 0), (0, 0), (0, 0)))
        return list(values.reshape(-1, matrix.shape[0], width))


def response_constraints(phi, system, radius, agent=None):
    A, B = system._A, system._B2
    x, u, idx = phi.x, phi.u, phi.columns
    h = len(idx)
    sources = np.arange(len(A)) if agent is None else [agent]
    impulse = np.eye(len(A))[:, sources]
    diag = idx[np.arange(h), np.arange(h)].ravel()
    constraints = [x[:, diag] == np.tile(impulse, h)]
    if h > 1:
        upper = idx[np.triu_indices(h, 1)].ravel()
        constraints.extend([x[:, upper] == 0, u[:, upper] == 0])
        t, k = np.tril_indices(h, -1)
        current = x[:, idx[t, k].ravel()]
        previous = idx[t - 1, k].ravel()
        constraints.append(current == A @ x[:, previous] + B @ u[:, previous])
        if agent is None:
            following = idx[t, k + 1].ravel()
            constraints.append(current == A @ x[:, following] + B @ u[:, following])

    if phi.x_hat is not None:
        predicted = A @ phi.x_hat + B @ phi.u_hat
        first, last = idx[0].ravel(), idx[-1].ravel()
        constraints.extend([phi.x_hat[:, first] == 0, predicted[:, last] == 0])
        if h > 1:
            constraints.append(phi.x_hat[:, idx[1:].ravel()] == predicted[:, idx[:-1].ravel()])

    masks = locality_masks(A, B, radius)
    for feedback, forecast, mask in zip((x, u), (phi.x_hat, phi.u_hat), masks):
        outside = np.tile(~mask[:, sources], h * h)
        if outside.any():
            constraints.append(feedback[outside] == 0)
            if forecast is not None:
                constraints.append(forecast[outside] == 0)
    return constraints
