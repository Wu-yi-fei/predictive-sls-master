from copy import deepcopy

import numpy as np

from .base_process import SystemModel


class LTI_System(SystemModel):
    def __init__(self, n_x=0, n_w=0, n_u=0, n_y=0, n_z=0, **kwargs):
        super().__init__(**kwargs)
        self._n_x, self._n_w, self._n_u = n_x, n_w, n_u
        self._n_y, self._n_z = n_y, n_z
        self._A = np.zeros((n_x, n_x))
        self._B1 = np.zeros((n_x, n_w))
        self._B2 = np.zeros((n_x, n_u))
        self._C1 = np.zeros((n_z, n_x))
        self._D11 = np.zeros((n_z, n_w))
        self._D12 = np.zeros((n_z, n_u))
        self._C2 = np.zeros((n_y, n_x))
        self._D21 = np.zeros((n_y, n_w))
        self._D22 = np.zeros((n_y, n_u))

    def initialize(self, x0=None, hat_w=None):
        if x0 is not None:
            self._x0 = np.asarray(x0, dtype=float).reshape(self._n_x, 1)
        if self._x0 is None:
            self._x0 = np.zeros((self._n_x, 1))
        self._x = self._x0.copy()
        self._update_outputs()

    def _update_outputs(self):
        if not self._ignore_output and self._C1 is not None:
            self._z = self._C1 @ self._x
        if not self._state_feedback:
            self._y = self._C2 @ self._x

    def measurementConverge(self, u, w=None, hat_w=None):
        if self._state_feedback:
            return self.getState()
        return self._y + self._D22 @ u + (self._D21 @ w if w is not None else 0)

    def systemProgress(self, u, w=None):
        self._x = self._A @ self._x + self._B2 @ u
        if w is not None:
            self._x += self._B1 @ w
        self._update_outputs()

    def system_copy(self):
        return deepcopy(self)

    def updateAction(self, new_act_ids=None):
        ids = [] if new_act_ids is None else new_act_ids
        system = self.system_copy()
        system._B2 = self._B2[:, ids]
        system._D12 = self._D12[:, ids]
        system._D22 = self._D22[:, ids]
        system._n_u = len(ids)
        return system
