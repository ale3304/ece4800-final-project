"""Battery model from the handout (Section 2): constants, dynamics, feasibility repair.

Sign convention: p > 0 charges (buys), p < 0 discharges (sells). Revenue = -sum(price * p).
"""
import numpy as np

T = 24
S_MAX = 5.0
P_MIN = -2.5
P_MAX = 2.5
ETA_LOSSY = 0.95

# Safety margin kept inside every bound. The evaluator's tolerance is not announced yet,
# so we stay strictly inside the feasible set; the revenue cost is ~1e-5 $ per day.
MARGIN = 1e-6


def eta(lossy):
    return ETA_LOSSY if lossy else 1.0


def step(s, p, lossy):
    """True (nonconvex in the lossy case) storage dynamics for one hour."""
    e = eta(lossy)
    return s + e * max(p, 0.0) + min(p, 0.0) / e


def trajectory(p, s0, lossy):
    """Stored energy s_1..s_{T+1} for a schedule p starting from s0."""
    s = np.empty(len(p) + 1)
    s[0] = s0
    for t, pt in enumerate(p):
        s[t + 1] = step(s[t], float(pt), lossy)
    return s


def is_feasible(p, s0, lossy, tol=1e-9):
    p = np.asarray(p, dtype=float).ravel()
    if p.shape != (T,) or not np.all(np.isfinite(p)):
        return False
    if p.min() < P_MIN - tol or p.max() > P_MAX + tol:
        return False
    s = trajectory(p, s0, lossy)
    return bool(s.min() >= -tol and s.max() <= S_MAX + tol)


def repair(p, s0, lossy, margin=MARGIN):
    """Project a schedule onto the feasible set hour by hour under the TRUE dynamics.

    This is the last step of every scheduler: whatever the optimizer returned, the output
    is guaranteed feasible. Each p_t is clipped to the power limits and to the charge /
    discharge room that the current stored energy allows. p_t = 0 is always allowed, so
    the result is feasible for any s0 in [0, S_MAX].
    """
    e = eta(lossy)
    p = np.nan_to_num(np.asarray(p, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros(len(p))
    s = float(s0)
    for t in range(len(p)):
        hi = min(P_MAX - margin, max(0.0, (S_MAX - margin - s) / e))
        lo = max(P_MIN + margin, min(0.0, -(s - margin) * e))
        pt = min(max(float(p[t]), lo), hi)
        if abs(pt) < 1e-12:
            pt = 0.0
        out[t] = pt
        s = step(s, pt, lossy)
    return out


def revenue(p, prices):
    return -float(np.dot(np.asarray(prices, dtype=float).ravel(), np.asarray(p, dtype=float).ravel()))
