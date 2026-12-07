# Daily schedule for a price forecast lam: LP in charge c, discharge d (p = c - d) and stored
# energy s, solved with SciPy (HiGHS). Lossy: if c and d overlap in an hour the relaxation is
# not exact and the problem is re-solved with one binary per hour (MILP).
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

from .battery import T, S_MAX, P_MIN, P_MAX, eta, repair

_SIMUL_TOL = 1e-6


# rows s_{t+1} - s_t - e*c_t + d_t/e = 0 over the columns [c (T), d (T), s_2..s_{T+1}]
def dynamics(e):
    A = sparse.lil_matrix((T, 3 * T))
    for t in range(T):
        A[t, t], A[t, T + t], A[t, 2 * T + t] = -e, 1.0 / e, 1.0
        if t > 0:
            A[t, 2 * T + t - 1] = -1.0
    return A.tocsr()


# net schedule p (24,), feasible under the true dynamics
def solve_schedule(lam, s0, lossy=False):
    lam = np.asarray(lam, dtype=float).ravel()
    s0 = float(min(max(s0, 0.0), S_MAX))
    cost = np.concatenate([lam, -lam, np.zeros(T)])
    A = dynamics(eta(lossy))
    b = np.zeros(T)
    b[0] = s0
    ub = np.concatenate([np.full(T, P_MAX), np.full(T, -P_MIN), np.full(T, S_MAX)])
    res = linprog(cost, A_eq=A, b_eq=b, bounds=list(zip(np.zeros(3 * T), ub)), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    c, d = res.x[:T], res.x[T:2 * T]
    if lossy and np.any(np.minimum(c, d) > _SIMUL_TOL):
        # binaries z_t: c_t <= P_MAX z_t, d_t <= -P_MIN (1 - z_t)
        I, O = sparse.identity(T, format="csr"), sparse.csr_matrix((T, T))
        cons = [LinearConstraint(sparse.hstack([A, O]).tocsr(), b, b),
                LinearConstraint(sparse.hstack([I, O, O, -P_MAX * I]), -np.inf, 0.0),
                LinearConstraint(sparse.hstack([O, I, O, -P_MIN * I]), -np.inf, -P_MIN)]
        r2 = milp(np.concatenate([cost, np.zeros(T)]), constraints=cons,
                  integrality=np.concatenate([np.zeros(3 * T), np.ones(T)]),
                  bounds=Bounds(np.zeros(4 * T), np.concatenate([ub, np.ones(T)])))
        if r2.status == 0 and r2.x is not None:
            c, d = r2.x[:T], r2.x[T:2 * T]
    return repair(c - d, s0, lossy)
