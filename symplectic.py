import numpy as np


def verlet_step(q, p, grad_V, dt: float):
    p_half = p - 0.5 * dt * grad_V(q)
    q_next = q + dt * p_half
    p_next = p_half - 0.5 * dt * grad_V(q_next)
    return q_next, p_next


def yoshida4_step(q, p, grad_V, dt: float):
    cbrt2 = 2.0 ** (1.0 / 3.0)
    w0 = -cbrt2 / (2.0 - cbrt2)
    w1 = 1.0 / (2.0 - cbrt2)
    c = (0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1)
    d = (w1, w0, w1, 0.0)

    qc, pc = q.copy(), p.copy()
    for ci, di in zip(c, d):
        qc = qc + ci * dt * pc
        if di != 0.0:
            pc = pc - di * dt * grad_V(qc)
    return qc, pc


def integrate_hamiltonian(q0, p0, V_func, grad_V, dt: float, n_steps: int, method: str = "yoshida4"):
    q = np.array(q0, dtype=float)
    p = np.array(p0, dtype=float)
    step_fn = yoshida4_step if method == "yoshida4" else verlet_step
    energies = [0.5 * np.dot(p, p) + V_func(q)]
    traj = [q.copy()]
    for _ in range(n_steps):
        q, p = step_fn(q, p, grad_V, dt)
        energies.append(0.5 * np.dot(p, p) + V_func(q))
        traj.append(q.copy())
    return np.array(traj), np.array(energies)
