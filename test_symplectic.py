import numpy as np
from symplectic import integrate_hamiltonian


def kepler_V(q):
    return -1.0 / np.linalg.norm(q)


def kepler_grad_V(q):
    r = np.linalg.norm(q)
    return q / (r ** 3)


def test_yoshida4_kepler_long_orbit_energy_bound():
    e = 0.5
    q0 = np.array([1.0 - e, 0.0])
    p0 = np.array([0.0, np.sqrt((1.0 + e) / (1.0 - e))])
    _, E_v = integrate_hamiltonian(q0, p0, kepler_V, kepler_grad_V, dt=0.02, n_steps=2000, method="verlet")
    _, E_y = integrate_hamiltonian(q0, p0, kepler_V, kepler_grad_V, dt=0.02, n_steps=2000, method="yoshida4")
    drift_v = np.max(np.abs(E_v - E_v[0]))
    drift_y = np.max(np.abs(E_y - E_y[0]))
    assert drift_v < 2e-3
    assert drift_y < 1e-6
    assert drift_y < drift_v * 1e-2
