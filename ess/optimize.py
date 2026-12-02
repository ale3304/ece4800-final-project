"""The day's scheduling problem for a price forecast `lam`, in CVXPY (solved by HiGHS).

Charge c_t >= 0 and discharge d_t >= 0, net exchange p_t = c_t - d_t, over the 24 hours:

    maximize   -lam^T (c - d)  -  delta^T (c + d)
    subject to s_{t+1} = s_t + eta*c_t - d_t/eta,   s_1 given,   0 <= s_t <= S_MAX,
               0 <= c_t <= P_MAX,   0 <= d_t <= -P_MIN.

Robust term. delta^T (c + d) = delta^T |p| is the closed form of the worst case of the
revenue over the box {|e_t| <= delta_t} of forecast errors e = price - lam, i.e. the problem
solved is  max_p min_e -(lam + e)^T p.  delta = None is the plain LP.

Lossy battery. The split (c, d) is the standard convex relaxation of the nonconvex dynamics
s_{t+1} = s_t + eta*max(p,0) + min(p,0)/eta. It is exact unless the solution charges and
discharges in the same hour, which can only pay off at negative prices (Al Taha & Bitar,
arXiv:2403.14010). When that happens the problem is solved again with one binary z_t per
hour (c_t <= P_MAX z_t, d_t <= -P_MIN (1 - z_t)): a mixed-integer linear program.
"""
import numpy as np
import cvxpy as cp

from .battery import T, S_MAX, P_MIN, P_MAX, eta, repair

_CACHE = {}
_SIMUL_TOL = 1e-6


class _Problem:
    """One parametrised problem, built once and re-solved with new numbers every day."""

    def __init__(self, lossy, box, integer):
        e = eta(lossy)
        self.lam = cp.Parameter(T)
        self.s0 = cp.Parameter(nonneg=True)
        self.delta = cp.Parameter(T, nonneg=True) if box else None
        c = cp.Variable(T, nonneg=True)
        d = cp.Variable(T, nonneg=True)
        s = cp.Variable(T + 1)
        cons = [s[0] == self.s0, s[1:] == s[:-1] + e * c - d / e, s >= 0, s <= S_MAX,
                c <= P_MAX, d <= -P_MIN]
        if integer:
            z = cp.Variable(T, boolean=True)
            cons += [c <= P_MAX * z, d <= -P_MIN * (1 - z)]
        obj = -self.lam @ (c - d)
        if box:
            obj = obj - self.delta @ (c + d)
        self.c, self.d = c, d
        self.prob = cp.Problem(cp.Maximize(obj), cons)

    def solve(self, lam, s0, delta):
        self.lam.value = lam
        self.s0.value = float(min(max(s0, 0.0), S_MAX))
        if self.delta is not None:
            self.delta.value = delta
        self.prob.solve(solver=cp.HIGHS)
        if self.c.value is None:
            raise RuntimeError(f"solver status {self.prob.status}")
        return np.maximum(self.c.value, 0.0), np.maximum(self.d.value, 0.0)


def _get(lossy, box, integer):
    key = (bool(lossy), box, integer)
    if key not in _CACHE:
        _CACHE[key] = _Problem(*key)
    return _CACHE[key]


def solve_schedule(lam, s0, lossy=False, delta=None):
    """Net schedule p (24,) for the forecast `lam`, feasible under the true dynamics.

    delta: per-hour error radius of the box-robust term, or None for the plain LP.
    """
    lam = np.asarray(lam, dtype=float).ravel()
    box = delta is not None
    delta = None if delta is None else np.asarray(delta, dtype=float).ravel()
    c, d = _get(lossy, box, False).solve(lam, s0, delta)
    if lossy and np.any(np.minimum(c, d) > _SIMUL_TOL):       # relaxation not exact: MILP
        c, d = _get(lossy, box, True).solve(lam, s0, delta)
    return repair(c - d, s0, lossy)
