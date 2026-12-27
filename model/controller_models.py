import control as ctrl
import numpy as np

from .base_process import ControllerModel


class OpenLoop_Controller(ControllerModel):
    def __init__(self, n_u=0):
        self._u = np.zeros((n_u, 1))

    def getControl(self, y, **kwargs):
        return self._u.copy()


class Causal_StateFeedback_Controller(ControllerModel):
    def __init__(self, A, B, Q, R, _horizon=1):
        self._P, _, self._K = ctrl.dare(A, B, Q, R)
        self._horizon = _horizon
        self._u = np.zeros((B.shape[1], 1))

    def initialize(self):
        self._u.fill(0)

    def getControl(self, y, **kwargs):
        self._u = -self._K @ y
        return self._u.copy()


class Noncausal_StateFeedback_Controller(Causal_StateFeedback_Controller):
    def __init__(self, A, B, Q, R, d, _horizon=1, _locality=False):
        super().__init__(A, B, Q, R, _horizon)
        D = np.linalg.solve(R + B.T @ self._P @ B, B.T)
        F = A - B @ self._K
        mask = 1
        if _locality:
            if B.shape[1] != A.shape[0]:
                raise ValueError("Localized Riccati control requires one input per state.")
            graph = (A != 0) | np.eye(len(A), dtype=bool)
            mask = np.linalg.matrix_power(graph, d)
            self._K = self._K * mask
        self._preview = []
        for _ in range(_horizon):
            self._preview.append((D @ self._P) * mask)
            D = D @ F.T

    def initialize(self, hat_ws=None, *, hat_delta0=None):
        self.hat_ws = hat_ws if hat_ws is not None else hat_delta0
        if self.hat_ws is None or len(self.hat_ws) < self._horizon:
            raise ValueError("A full forecast is required for noncausal Riccati control.")
        return self.getControl(np.zeros((self._K.shape[1], 1)), t=0)

    def getControl(self, y, t=None):
        if t is None:
            t = self._next_step
        if not 0 <= t < self._horizon:
            raise IndexError("Riccati control horizon exceeded.")
        self._next_step = t + 1
        self._u = -self._K @ y
        for gain, w in zip(self._preview, self.hat_ws[t : self._horizon]):
            self._u -= gain @ w
        return self._u.copy()


def _vectors(values, n):
    if values is None:
        return []
    return list(np.asarray(values, dtype=float).reshape(-1, n, 1))


def _apply(blocks, offset, signals):
    return sum(blocks[offset + k] @ value for k, value in enumerate(signals))


class SLS_StateFeedback_Controller(ControllerModel):
    def __init__(self, n_x=0, n_u=0, FIR_horizon=1):
        self._n_x = n_x
        self._n_u = n_u
        self._fir_horizon = FIR_horizon
        self._Phi_x = []
        self._Phi_u = []
        self._delta = []
        self._bar_delta = []
        self._u = np.zeros((n_u, 1))

    def initialize(self, delta0=None):
        self._delta = _vectors(delta0, self._n_x)
        self._bar_delta = [np.zeros_like(w) for w in self._delta]
        self._u.fill(0)

    def _forecast(self, t):
        return np.zeros((self._n_x, 1)), 0

    def getControl(self, y, t=None):
        if t is None:
            t = len(self._delta)
        if not 0 <= t < self._fir_horizon:
            raise IndexError("SLS control horizon exceeded.")
        if t != len(self._delta):
            raise ValueError("SLS control steps must be consecutive.")
        offset = t * (self._fir_horizon + 1)
        x_hat, u_hat = self._forecast(t)
        self._delta.append(y - _apply(self._Phi_x, offset, self._delta))
        self._bar_delta.append(x_hat - _apply(self._Phi_x, offset, self._bar_delta))
        w = np.subtract(self._delta, self._bar_delta)
        self._u = _apply(self._Phi_u, offset, w) + u_hat
        return self._u.copy()


class Predictive_SLS_StateFeedback_Controller(SLS_StateFeedback_Controller):
    def __init__(self, n_x=0, n_u=0, FIR_horizon=1):
        super().__init__(n_x, n_u, FIR_horizon)
        self._Phi_hat_x = []
        self._Phi_hat_u = []
        self._hat_delta = []

    def initialize(self, delta0=None, hat_delta0=None):
        super().initialize(delta0)
        self._hat_delta = _vectors(hat_delta0, self._n_x)
        if hat_delta0 is not None and len(self._hat_delta) != self._fir_horizon:
            raise ValueError("Expected one forecast vector per horizon step.")

    def _forecast(self, t):
        if self._fir_horizon == 1 or not self._hat_delta:
            return super()._forecast(t)
        offset = t * self._fir_horizon + 1
        forecast = self._hat_delta[:-1]
        return _apply(self._Phi_hat_x, offset, forecast), _apply(self._Phi_hat_u, offset, forecast)
