"""Battery model, schedule optimizers, and feasibility tools (lossless + lossy).

Sign convention (assignment Section 2): p > 0 charges (buys), p < 0 discharges (sells).
Revenue for a day = -sum_t price_t * p_t.

Optimizers solve, for given (forecast) prices c, initial energy s0 and a terminal
value v ($ per MWh left in storage at the end of the day):

    min_p  sum_t c_t p_t  -  v * s_{T+1}
    s.t.   P_MIN <= p_t <= P_MAX,  0 <= s_t <= S_MAX,  storage dynamics.

Decision variables are split p = p_plus - p_minus with p_plus, p_minus >= 0, so
    s_{t+1} = s_t + ETA_IN * p_plus_t - p_minus_t / ETA_OUT.
For the lossless battery (eta = 1) this LP is exact. For the lossy battery the LP
is a convex relaxation (it can charge and discharge in the same hour, which is only
attractive at negative prices); `solve_lossy_milp` adds one binary per hour to
forbid that and is used for the actual lossy schedules.
"""

import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

T = 24
S_MAX = 5.0
P_MIN = -2.5
P_MAX = 2.5
ETA_LOSSY = 0.95


def etas(lossy):
    return (ETA_LOSSY, ETA_LOSSY) if lossy else (1.0, 1.0)


# ----------------------------------------------------------------------------- dynamics
def storage_path(p, s0, eta_in=1.0, eta_out=1.0):
    """Stored energy s_1..s_{H+1} for grid schedule p (exact, nonconvex lossy model)."""
    p = np.asarray(p, float).ravel()
    ds = eta_in * np.maximum(p, 0) + np.minimum(p, 0) / eta_out
    return np.concatenate([[s0], s0 + np.cumsum(ds)])


def is_feasible(p, s0, eta_in=1.0, eta_out=1.0, tol=1e-6):
    p = np.asarray(p, float).ravel()
    if p.shape != (T,) or not np.all(np.isfinite(p)):
        return False
    s = storage_path(p, s0, eta_in, eta_out)
    return (p.min() >= P_MIN - tol and p.max() <= P_MAX + tol
            and s.min() >= -tol and s.max() <= S_MAX + tol)


def make_feasible(p, s0, eta_in=1.0, eta_out=1.0, margin=1e-7):
    """Clip a schedule hour by hour so the exact dynamics stay within all limits.

    Changes nothing for an already-feasible schedule (beyond `margin`); it is the
    safety net that guarantees we never return an infeasible schedule.
    """
    p = np.clip(np.asarray(p, float).ravel(), P_MIN, P_MAX)
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite schedule")
    s = float(s0)
    lo, hi = margin, S_MAX - margin
    for t in range(len(p)):
        if p[t] > 0:
            p[t] = min(p[t], max(hi - s, 0.0) / eta_in)
        elif p[t] < 0:
            p[t] = max(p[t], -max(s - lo, 0.0) * eta_out)
        s += eta_in * max(p[t], 0.0) + min(p[t], 0.0) / eta_out
    return p


# ----------------------------------------------------------------------------- optimizers
def solve_relaxed(prices, s0, v=0.0, eta_in=1.0, eta_out=1.0):
    """Batched LP. prices (N, H); s0, v scalar or (N,). Returns net schedules (N, H).

    All N days are solved in one block-diagonal LP (fast for training).
    """
    prices = np.atleast_2d(np.asarray(prices, float))
    N, H = prices.shape
    s0 = np.clip(np.broadcast_to(np.asarray(s0, float), (N,)), 0.0, S_MAX)
    v = np.broadcast_to(np.asarray(v, float), (N,))

    L = sp.csr_matrix(np.tril(np.ones((H, H))))
    blk = sp.vstack([sp.hstack([eta_in * L, -L / eta_out]),     # s_{t+1} <= S_MAX
                     sp.hstack([-eta_in * L, L / eta_out])])    # s_{t+1} >= 0
    A = sp.kron(sp.identity(N, format="csr"), blk, format="csr")
    b = np.hstack([np.repeat((S_MAX - s0)[:, None], H, 1),
                   np.repeat(s0[:, None], H, 1)]).ravel()
    c = np.hstack([prices - v[:, None] * eta_in,
                   -prices + v[:, None] / eta_out]).ravel()
    ub = np.tile(np.r_[np.full(H, P_MAX), np.full(H, -P_MIN)], N)
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([np.zeros_like(ub), ub]),
                  method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x.reshape(N, 2 * H)
    return x[:, :H] - x[:, H:]


def solve_lossy_milp(prices, s0, v=0.0, eta_in=ETA_LOSSY, eta_out=ETA_LOSSY,
                     time_limit=5.0):
    """Exact single-day lossy schedule (no simultaneous charge/discharge)."""
    c_hat = np.asarray(prices, float).ravel()
    H = len(c_hat)
    s0 = float(np.clip(s0, 0.0, S_MAX))
    L, I, Z = np.tril(np.ones((H, H))), np.eye(H), np.zeros((H, H))
    c = np.r_[c_hat - v * eta_in, -c_hat + v / eta_out, np.zeros(H)]
    cons = [
        LinearConstraint(np.hstack([eta_in * L, -L / eta_out, Z]), -s0, S_MAX - s0),
        LinearConstraint(np.hstack([I, Z, -P_MAX * I]), -np.inf, 0.0),      # charge only if b=1
        LinearConstraint(np.hstack([Z, I, -P_MIN * I]), -np.inf, -P_MIN),   # discharge only if b=0
    ]
    res = milp(c, constraints=cons, integrality=np.r_[np.zeros(2 * H), np.ones(H)],
               bounds=Bounds(0, np.r_[np.full(H, P_MAX), np.full(H, -P_MIN), np.ones(H)]),
               options={"time_limit": time_limit})
    if res.status != 0:
        print(f"lossy MILP: {res.message}", file=sys.stderr)
    if res.x is None:
        return solve_relaxed(c_hat, s0, v, eta_in, eta_out)[0]
    return res.x[:H] - res.x[H:2 * H]


def solve_day(prices, s0, v, lossy):
    """Schedule one day against (forecast) prices, then guarantee feasibility."""
    e_in, e_out = etas(lossy)
    if lossy:
        p = solve_lossy_milp(prices, s0, v, e_in, e_out)
    else:
        p = solve_relaxed(prices, s0, v)[0]
    return make_feasible(p, s0, e_in, e_out)


def terminal_value(past_prices, q, lossy, days_remaining):
    """$ value per MWh still stored at day end (0 on the last day: it earns nothing).

    Estimated as the q-quantile of the last 7 days' realized prices; for the lossy
    battery, a stored MWh only delivers ETA_OUT MWh to the grid.
    """
    if days_remaining <= 0:
        return 0.0
    v = max(float(np.quantile(past_prices, q)), 0.0)
    return v * (ETA_LOSSY if lossy else 1.0)


def perfect_foresight_revenue(prices_block, lossy, s0=S_MAX):
    """Upper bound: one LP over the whole contiguous block with the true prices.

    Exact for lossless; for lossy it is the LP relaxation (still a valid upper bound).
    """
    e_in, e_out = etas(lossy)
    flat = np.asarray(prices_block, float).ravel()[None, :]
    p = solve_relaxed(flat, s0, 0.0, e_in, e_out)
    return float(-(flat * p).sum())
