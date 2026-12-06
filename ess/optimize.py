# Daily schedule for a price forecast lam: LP in charge c and discharge d (p = c - d), via CVXPY.
# Lossy: if c and d overlap in an hour the relaxation is not exact and the problem is
# re-solved with one binary per hour (MILP).
import numpy as np
import cvxpy as cp

from .battery import T, S_MAX, P_MIN, P_MAX, eta, repair

_CACHE = {}
_SIMUL_TOL = 1e-6


# built once per (lossy, integer), re-solved with new numbers
class _Problem:
    def __init__(self, lossy, integer):
        e = eta(lossy)
        self.lam = cp.Parameter(T)
        self.s0 = cp.Parameter(nonneg=True)
        c = cp.Variable(T, nonneg=True)
        d = cp.Variable(T, nonneg=True)
        s = cp.Variable(T + 1)
        cons = [s[0] == self.s0, s[1:] == s[:-1] + e * c - d / e, s >= 0, s <= S_MAX,
                c <= P_MAX, d <= -P_MIN]
        if integer:
            z = cp.Variable(T, boolean=True)
            cons += [c <= P_MAX * z, d <= -P_MIN * (1 - z)]
        obj = -self.lam @ (c - d)
        self.c, self.d = c, d
        self.prob = cp.Problem(cp.Maximize(obj), cons)

    def solve(self, lam, s0):
        self.lam.value = lam
        self.s0.value = float(min(max(s0, 0.0), S_MAX))
        self.prob.solve(solver=cp.HIGHS)
        if self.c.value is None:
            raise RuntimeError(f"solver status {self.prob.status}")
        return np.maximum(self.c.value, 0.0), np.maximum(self.d.value, 0.0)


def _get(lossy, integer):
    key = (bool(lossy), integer)
    if key not in _CACHE:
        _CACHE[key] = _Problem(*key)
    return _CACHE[key]


# net schedule p (24,), feasible under the true dynamics
def solve_schedule(lam, s0, lossy=False):
    lam = np.asarray(lam, dtype=float).ravel()
    c, d = _get(lossy, False).solve(lam, s0)
    if lossy and np.any(np.minimum(c, d) > _SIMUL_TOL):       # relaxation not exact: MILP
        c, d = _get(lossy, True).solve(lam, s0)
    return repair(c - d, s0, lossy)
