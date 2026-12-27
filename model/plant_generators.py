import numpy as np

from .system_models import LTI_System


def generate_matrices_from_ABCD(system_model, A=None, B=None, C=None, D=None):
    plant = system_model
    w, z = plant._n_w, plant._n_z
    plant._A = A
    plant._B1, plant._B2 = (None, None) if B is None else (B[:, :w], B[:, w : w + plant._n_u])
    plant._C1, plant._C2 = (None, None) if C is None else (C[:z], C[z : z + plant._n_y])
    if D is None:
        plant._D11 = plant._D12 = plant._D21 = plant._D22 = None
    else:
        plant._D11, plant._D12 = D[:z, :w], D[:z, w : w + plant._n_u]
        plant._D21, plant._D22 = D[z : z + plant._n_y, :w], D[z : z + plant._n_y, w : w + plant._n_u]


def generate_BCD_and_zero_initialization(system_model):
    plant = system_model
    plant._n_w = plant._n_x
    plant._B1 = np.eye(plant._n_x)
    plant._C1 = np.eye(plant._n_x)
    plant._D12 = np.eye(plant._n_u)
    plant._D22 = np.zeros((plant._n_y, plant._n_u))
    if not plant._state_feedback:
        plant._C2 = np.eye(plant._n_y, plant._n_x)
    plant.initialize()


def chain(n=16, coupling=0.5):
    plant = LTI_System(n_x=n, n_w=n, n_u=n)
    plant._A = np.eye(n) + coupling * (np.eye(n, k=1) + np.eye(n, k=-1))
    plant._B2 = plant._A.copy()
    generate_BCD_and_zero_initialization(plant)
    return plant


def _actuators(plant, density, rng=None):
    n = plant._n_x
    m = plant._n_u = int(np.ceil(n * density))
    plant._B2 = np.zeros((n, m))
    if m:
        rows = (np.arange(m) / density).astype(int) % n
        plant._B2[rows, np.arange(m)] = 1 if rng is None else rng.randn(m)


def generate_doubly_stochastic_chain(system_model, rho=0, actuator_density=1, alpha=0):
    n = system_model._n_x
    if n:
        diff = np.diff(np.eye(n), axis=0)
        system_model._A = rho * (np.eye(n) - alpha * diff.T @ diff)
        _actuators(system_model, actuator_density)


def generate_random_chain(system_model, rho=1, actuator_density=1, random_seed=None):
    n = system_model._n_x
    if n:
        rng = np.random.RandomState(random_seed) if random_seed is not None else np.random
        A = np.eye(n) + np.diag(rng.randn(n - 1), 1) + np.diag(rng.randn(n - 1), -1)
        system_model._A = A * (rho / np.max(np.abs(np.linalg.eigvals(A))))
        _actuators(system_model, actuator_density, rng)
