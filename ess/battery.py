# Battery model. p > 0 charges, p < 0 discharges; revenue = -sum(price * p).
import numpy as np

T = 24
S_MAX = 5.0
P_MIN = -2.5
P_MAX = 2.5
ETA_LOSSY = 0.95

MARGIN = 1e-6   # stay strictly inside every bound


def eta(lossy):
    return ETA_LOSSY if lossy else 1.0


# one hour of the true dynamics (nonconvex when lossy)
def step(s, p, lossy):
    e = eta(lossy)
    return s + e * max(p, 0.0) + min(p, 0.0) / e


# stored energy s_1..s_{T+1}
def trajectory(p, s0, lossy):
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


# clip each hour to the power limits and the room left; the result is always feasible
def repair(p, s0, lossy, margin=MARGIN):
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
