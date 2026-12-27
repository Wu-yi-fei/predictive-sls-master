import numpy as np

from .base_process import NoiseModel


class ZeroNoise(NoiseModel):
    def __init__(self, n_w=0):
        self.setDimension(n_w)

    def setDimension(self, n_w):
        self._n_w = n_w

    def getNoise(self, **kwargs):
        return np.zeros((self._n_w, 1))


class GaussianNoise(NoiseModel):
    def __init__(self, n_w=0, mu=0, sigma=1):
        self._n_w, self._mu, self._sigma = n_w, mu, sigma

    def getNoise(self, **kwargs):
        return np.random.normal(self._mu, self._sigma, (self._n_w, 1))


class FixedNoiseVector(NoiseModel):
    def __init__(self, n_w=0, horizon=0, FIR_horizon=0):
        self._n_w, self._horizon, self._fir_horizon = n_w, horizon, FIR_horizon
        self._w = []
        self.startAtTime()

    @classmethod
    def from_array(cls, values):
        values = np.asarray(values, dtype=float)
        horizon, n_w = values.shape[:2]
        noise = cls(n_w, horizon, horizon)
        noise.setNoise(values)
        return noise

    def initialize(self):
        self.startAtTime(self._t0)

    def startAtTime(self, t=0):
        self._t = self._t1 = self._t0 = t

    def generateNoiseFromNoiseModelInstance(self, noise_model):
        self._n_w = noise_model._n_w
        self.setNoise([noise_model.getNoise() for _ in range(self._horizon)])

    def generateNoiseFromNoiseModel(self, cls=ZeroNoise):
        self.generateNoiseFromNoiseModelInstance(cls(n_w=self._n_w))

    def setNoise(self, w):
        values = np.asarray(w, dtype=float)
        self._horizon = len(values)
        self._w = list(values.reshape(self._horizon, self._n_w, 1))

    def getNoise(self, **kwargs):
        if self._t >= self._horizon:
            return np.zeros((self._n_w, 1))
        self._t += 1
        return self._w[self._t - 1]

    def getFutureNoise(self, **kwargs):
        t = self._t1 + self._fir_horizon
        if t >= self._horizon:
            return np.zeros((self._n_w, 1))
        self._t1 += 1
        return self._w[t]

    def trajectory(self, **kwargs):
        return self._w[: self._fir_horizon]

    getNoiseTrajectroy = getNoiseTrajectroy1 = trajectory
