"""End-to-end (decision-focused) training loss: SPO+ of Elmachtoub & Grigas (2022).

The scheduler solves p*(c_hat) = argmin_{p in P} c_hat^T p (buying cost; revenue is -c^T p)
for a forecast c_hat and is paid on the realized prices c. The regret
c^T p*(c_hat) - c^T p*(c) is piecewise constant in c_hat, so it has no useful gradient.

Partial minimisation. Minimise the schedule out of the downstream problem:

        g(v) = inf_{p in P} v^T p .

g is concave (an infimum of linear functions) and p*(v) is a supergradient of it. SPO+ is

        L(c_hat; c) = -g(2 c_hat - c) + 2 c_hat^T p*(c) - c^T p*(c)  >=  regret,
        dL/dc_hat   = 2 * ( p*(c) - p*(2 c_hat - c) ),

convex in c_hat. One LP solve per sample gives an exact subgradient, with no
differentiation through the solver; the forecaster's weights get it by backpropagation.

The LP oracle keeps one HiGHS model alive and only edits its cost vector and the initial
energy: training solves the same LP tens of thousands of times. P is the feasible set of
optimize.py starting from energy s0 (for the lossy battery: its convex relaxation).
"""
import numpy as np
import scipy.sparse as sp

from .battery import T, S_MAX, P_MIN, P_MAX, eta

class LPOracle:
    """argmin_{p in P(s0)} c^T p for many cost vectors c: one HiGHS model, re-solved."""

    def __init__(self, lossy):
        import highspy
        e = eta(lossy)
        self.h = h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = 3 * T, T            # columns: c_t, d_t, s_{t+1}
        lp.col_cost_ = np.zeros(3 * T)
        lp.col_lower_ = np.zeros(3 * T)
        lp.col_upper_ = np.concatenate([np.full(T, P_MAX), np.full(T, -P_MIN), np.full(T, S_MAX)])
        rows, cols, vals = [], [], []
        for t in range(T):                              # s_{t+1} - s_t - e*c_t + d_t/e = 0
            rows += [t, t, t]
            cols += [t, T + t, 2 * T + t]
            vals += [-e, 1.0 / e, 1.0]
            if t > 0:
                rows.append(t); cols.append(2 * T + t - 1); vals.append(-1.0)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(T, 3 * T))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        lp.row_lower_ = np.zeros(T)
        lp.row_upper_ = np.zeros(T)
        h.passModel(lp)

    def argmin(self, C, s0):
        """Row-wise p*(c) for cost vectors C (n x 24) and initial energies s0 (n,)."""
        C = np.atleast_2d(np.asarray(C, dtype=float))
        out = np.empty(C.shape)
        idx = np.arange(2 * T, dtype=np.int32)
        for i in range(len(C)):
            self.h.changeColsCost(2 * T, idx, np.concatenate([C[i], -C[i]]))
            s = float(min(max(s0[i], 0.0), S_MAX))
            self.h.changeRowBounds(0, s, s)
            self.h.run()
            x = np.asarray(self.h.getSolution().col_value)
            out[i] = x[:T] - x[T:2 * T]
        return out


def spo_plus(c_hat, c_true, p_true, s0, oracle, weight):
    """A torch scalar whose gradient with respect to c_hat is the SPO+ subgradient.

    c_hat: torch (n x 24) forecasts in $/MWh; c_true: realized prices; p_true = p*(c_true);
    weight: per-day weight (1 / price scale, so volatile weeks do not dominate).
    """
    import torch
    p_adv = oracle.argmin(2 * c_hat.detach().numpy() - c_true, s0)    # p*(2 c_hat - c)
    direction = torch.tensor(2 * (p_true - p_adv) * weight[:, None], dtype=c_hat.dtype)
    return (c_hat * direction).sum(1).mean()
