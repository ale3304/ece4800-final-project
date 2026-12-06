# Daily schedule for a price forecast lam: LP in charge c and discharge d (p = c - d), solved
# with SciPy's HiGHS (linprog). Lossy: if c and d overlap in an hour the relaxation is not exact
# and the problem is re-solved with one binary per hour (milp).
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

from .battery import T, S_MAX, P_MIN, P_MAX, eta, repair

_CACHE = {}
_SIMUL_TOL = 1e-6


# rows s_{t+1} - s_t - e*c_t + d_t/e = 0 over [c (T), d (T), s_1..s_T]; built once per battery
def _dynamics(lossy):
    if lossy not in _CACHE:
        e = eta(lossy)
        A = sparse.lil_matrix((T, 3 * T))
        for t in range(T):
            A[t, t], A[t, T + t], A[t, 2 * T + t] = -e, 1.0 / e, 1.0
            if t > 0:
                A[t, 2 * T + t - 1] = -1.0
        _CACHE[lossy] = A.tocsr()
    return _CACHE[lossy]


# net schedule p (24,), feasible under the true dynamics
def solve_schedule(lam, s0, lossy=False):
    lam = np.asarray(lam, dtype=float).ravel()
    lossy = bool(lossy)
    s0 = float(min(max(s0, 0.0), S_MAX))
    cost = np.concatenate([lam, -lam, np.zeros(T)])            # minimise lam @ (c - d)
    A = _dynamics(lossy)
    b = np.zeros(T)
    b[0] = s0
    ub = np.concatenate([np.full(T, P_MAX), np.full(T, -P_MIN), np.full(T, S_MAX)])
    res = linprog(cost, A_eq=A, b_eq=b, bounds=list(zip(np.zeros(3 * T), ub)), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    c, d = np.maximum(res.x[:T], 0.0), np.maximum(res.x[T:2 * T], 0.0)
    if lossy and np.any(np.minimum(c, d) > _SIMUL_TOL):       # relaxation not exact: MILP
        # binaries z_t: c_t <= 2.5 z_t, d_t <= 2.5 (1 - z_t)
        I = sparse.identity(T, format="csr")
        Z = sparse.csr_matrix((T, T))
        cons = [LinearConstraint(sparse.hstack([A, Z]).tocsr(), b, b),
                LinearConstraint(sparse.hstack([I, Z, Z, -P_MAX * I]), -np.inf, 0.0),
                LinearConstraint(sparse.hstack([Z, I, Z, -P_MIN * I]), -np.inf, -P_MIN)]
        r2 = milp(np.concatenate([cost, np.zeros(T)]), constraints=cons,
                  integrality=np.concatenate([np.zeros(3 * T), np.ones(T)]),
                  bounds=Bounds(np.zeros(4 * T), np.concatenate([ub, np.ones(T)])))
        if r2.status == 0 and r2.x is not None:
            c, d = np.maximum(r2.x[:T], 0.0), np.maximum(r2.x[T:2 * T], 0.0)
    return repair(c - d, s0, lossy)
