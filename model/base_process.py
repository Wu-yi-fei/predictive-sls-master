import numpy as np


class ObjBase:
    def initialize(self, **kwargs):
        pass

    def sanityCheck(self):
        return True


class SystemModel(ObjBase):
    def __init__(self, predictable=False, state_feedback=True, ignore_output=False):
        self._x0 = None
        self._x = np.empty(0)
        self._y = np.empty(0)
        self._z = np.empty(0)
        self.predictive_signal = predictable
        self._state_feedback = state_feedback
        self._ignore_output = ignore_output

    def getState(self):
        return self._x.copy()

    def getMeasurement(self):
        return self.getState() if self._state_feedback else self._y.copy()

    def getOutput(self):
        return None if self._ignore_output else self._z.copy()

    def stateFeedback(self, state_feedback=True):
        self._state_feedback = state_feedback

    def ignoreOutput(self, ignore_output=False):
        self._ignore_output = ignore_output

    def systemProgress(self, u, w=None):
        raise NotImplementedError


class ControllerModel(ObjBase):
    def controlConvergence(self, y, **kwargs):
        return self._u.copy()

    def getControl(self, y, **kwargs):
        raise NotImplementedError


class NoiseModel(ObjBase):
    def __init__(self, n_w=0):
        self._n_w = n_w

    def getNoise(self, **kwargs):
        return np.zeros((self._n_w, 1))


class Algorithm(ObjBase):
    def __init__(self, system_model=None):
        self.setSystemModel(system_model)

    def __lshift__(self, system):
        return self.setSystemModel(system)

    def setSystemModel(self, system_model):
        self._system_model = system_model
        return self

    def synthesizedControllerModel(self):
        raise NotImplementedError


class Simulator(ObjBase):
    def __init__(
        self,
        system=None,
        controller=None,
        noise=None,
        prediction=None,
        horizon=-1,
        convergence_threshold=1e-10,
    ):
        self._system = system
        self._controller = controller
        self._noise = noise
        self._pred = prediction
        self._horizon = horizon
        self._convergence_threshold = convergence_threshold
        self._time = 0

    def setSystem(self, system=None):
        self._system = system

    def setController(self, controller=None):
        self._controller = controller

    def setNoise(self, noise=None):
        self._noise = noise

    def setPrediction(self, prediction=None):
        self._pred = prediction

    def setHorizon(self, horizon=-1):
        self._horizon = horizon

    def setConvergenceThreshold(self, convergence_threshold=1e-10):
        self._convergence_threshold = convergence_threshold

    def initialize(self):
        self._time = 0
        self._system.initialize()
        if self._noise is not None:
            self._noise.initialize()
        if self._pred is None:
            self._controller.initialize()
        else:
            self._pred.initialize()
            self._controller.initialize(hat_delta0=self._pred.trajectory())

    def run(self, initialize=True):
        if self._system is None or self._controller is None:
            raise ValueError("A system and a controller are required.")
        if self._horizon < 0 or not self._system.sanityCheck():
            raise ValueError("Invalid simulation horizon or system.")
        if initialize:
            self.initialize()
        limit = getattr(self._controller, "_fir_horizon", None)
        if limit is not None and self._time + self._horizon > limit:
            raise ValueError("The simulation exceeds the synthesized FIR horizon.")
        xs, ys, zs, us, ws = [], [], [], [], []
        for _ in range(self._horizon):
            x = self._system.getState()
            u = self._controller.getControl(y=x, t=self._time)
            w = self._noise.getNoise() if self._noise is not None else np.zeros((self._system._n_w, 1))
            xs.append(x)
            ys.append(self._system.getMeasurement())
            zs.append(self._system.getOutput())
            us.append(u)
            ws.append(w.copy())
            self._system.systemProgress(u=u, w=w)
            self._time += 1
        return xs, ys, zs, us, ws


class Causal_Riccati(Simulator):
    def __init__(
        self,
        system=None,
        controller=None,
        noise=None,
        horizon=0,
        state_feedback=True,
        predictive=True,
        objective=None,
    ):
        super().__init__(system, controller, noise, horizon=horizon)

    def run(self, A, B, Q, R, initialize=True):
        xs, _, _, us, ws = super().run(initialize)
        return xs, us, ws


class Noncausal_Riccati_Optimal(Simulator):
    def __init__(
        self,
        system=None,
        controller=None,
        noise=None,
        prediction=None,
        horizon=0,
        state_feedback=True,
        predictive=True,
        objective=None,
    ):
        super().__init__(system, controller, noise, prediction, horizon)

    def run(self, A, B, Q, R, initialize=True):
        xs, _, _, us, ws = super().run(initialize)
        states = xs[1:] + [self._system.getState()] if xs else []
        return states, us, ws, self._controller.hat_ws
