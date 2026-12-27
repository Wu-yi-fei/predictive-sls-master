from typing import NamedTuple

import numpy as np

from .base_process import Simulator
from .noise_models import FixedNoiseVector
from .plant_generators import chain
from .PredSLS import synthesize
from .PredSLS.objective import trajectory_cost

__all__ = ["chain", "synthesize", "simulate", "Rollout"]


class Rollout(NamedTuple):
    x: np.ndarray
    u: np.ndarray
    w: np.ndarray
    cost: float


def simulate(system, controller, disturbance, forecast=None):
    noise = FixedNoiseVector.from_array(disturbance)
    prediction = None if forecast is None else FixedNoiseVector.from_array(forecast)
    simulator = Simulator(system, controller, noise, prediction, horizon=len(disturbance))
    xs, _, _, us, ws = simulator.run()
    Q, R = system._C1.T @ system._C1, system._D12.T @ system._D12
    x, u, w = (np.asarray(values)[:, :, 0] for values in (xs, us, ws))
    return Rollout(x, u, w, trajectory_cost(x, u, Q, R))
