"""SciPy-only scheduler (HiGHS through scipy.optimize) used when CVXPY is unavailable or fails.

Solves the nominal / box-robust problem of optimize.py:
    min  (lam + delta)^T c - (lam - delta)^T d
    s.t. s_{t+1} = s_t + eta*c_t - d_t/eta,  0 <= s <= S_MAX,  0 <= c, d <= 2.5
and, for the lossy battery, adds one binary per hour (no simultaneous charge and discharge)
when the relaxation is not exact.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

from .battery import S_MAX, P_MIN, P_MAX, eta as _eta, repair


def _dynamics(H, e):
    """Rows s_{t+1} - s_t - e*c_t + d_t/e = 0 over variables [c (H), d (H), s_1..s_H]."""
    A = sparse.lil_matrix((H, 3 * H))
    for t in range(H):
        A[t, t], A[t, H + t], A[t, 2 * H + t] = -e, 1.0 / e, 1.0
        if t > 0:
            A[t, 2 * H + t - 1] = -1.0
    return A.tocsr()


def solve(lam, s0, lossy=False, delta=None):
    lam = np.asarray(lam, dtype=float).ravel()
    H = len(lam)
    delta = np.zeros(H) if delta is None else np.asarray(delta, dtype=float).ravel()[:H]
    e = _eta(lossy)
    s0 = float(min(max(s0, 0.0), S_MAX))
    cost = np.concatenate([lam + delta, -(lam - delta), np.zeros(H)])
    A = _dynamics(H, e)
    b = np.zeros(H)
    b[0] = s0
    ub = np.concatenate([np.full(H, P_MAX), np.full(H, -P_MIN), np.full(H, S_MAX)])
    res = linprog(cost, A_eq=A, b_eq=b, bounds=list(zip(np.zeros(3 * H), ub)), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    c, d = res.x[:H], res.x[H:2 * H]
    if lossy and np.any(np.minimum(c, d) > 1e-6):
        # binaries z_t: c_t <= 2.5 z_t, d_t <= 2.5 (1 - z_t)
        n = 4 * H
        A2 = sparse.hstack([A, sparse.csr_matrix((H, H))]).tocsr()
        I = sparse.identity(H, format="csr")
        Z = sparse.csr_matrix((H, H))
        G1 = sparse.hstack([I, Z, Z, -P_MAX * I])            # c - 2.5 z <= 0
        G2 = sparse.hstack([Z, I, Z, -P_MIN * I])            # d + 2.5 z <= 2.5
        cons = [LinearConstraint(A2, b, b),
                LinearConstraint(G1, -np.inf, 0.0),
                LinearConstraint(G2, -np.inf, -P_MIN)]
        integrality = np.concatenate([np.zeros(3 * H), np.ones(H)])
        r2 = milp(np.concatenate([cost, np.zeros(H)]), constraints=cons, integrality=integrality,
                  bounds=Bounds(np.zeros(n), np.concatenate([ub, np.ones(H)])))
        if r2.status == 0 and r2.x is not None:
            c, d = r2.x[:H], r2.x[H:2 * H]
    return repair(c - d, s0, lossy)
