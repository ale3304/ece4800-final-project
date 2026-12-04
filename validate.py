# Walk-forward validation: each month from April is forecast by models fitted on the days
# before it, and the 275 validation days are run as one closed loop.
#   python validate.py [--refit]
import os
import sys
import numpy as np

from ess import battery as B
from ess.data import ROOT, build_dataset, load_config, SL_PAST_PR
from ess.features import scales
from ess.forest import Forest
from ess.linear import LinearCorrector
from ess.mlp import MLPCorrector
from ess.optimize import solve_schedule

FIRST_VAL_ROW = 91          # April 1
OOF = os.path.join(ROOT, "results", "oof")


def models(cfg):
    return {"spo_lossless": lambda: LinearCorrector(lossy=False, **cfg["linear"]),
            "spo_lossy": lambda: LinearCorrector(lossy=True, **cfg["linear"]),
            "mlp_lossless": lambda: MLPCorrector(lossy=False, **cfg["mlp"]),
            "mlp_lossy": lambda: MLPCorrector(lossy=True, **cfg["mlp"]),
            "forest": lambda: Forest(cfg["seed"], **cfg["forest"])}


# plain average of the three methods; the two models of a pair count as one method
def blend(f):
    return ((f["spo_lossless"] + f["spo_lossy"]) / 2 + (f["mlp_lossless"] + f["mlp_lossy"]) / 2 + f["forest"]) / 3


# (train_rows, val_rows) per calendar month, one day dropped at the boundary
def month_folds(months, first=FIRST_VAL_ROW):
    folds, start = [], first
    while start < len(months):
        end = start
        while end < len(months) and months[end] == months[start]:
            end += 1
        folds.append((np.arange(0, start - 1), np.arange(start, end)))
        start = end
    return folds


# out-of-fold forecasts {name: N x 24}, cached in results/oof/; NaN where never validated
def walk_forward(X, P, refit=False):
    out = {}
    os.makedirs(OOF, exist_ok=True)
    for name, make in models(load_config()).items():
        path = os.path.join(OOF, f"{name}.npy")
        if refit or not os.path.exists(path):
            pred = np.full(P.shape, np.nan)
            for tr, va in month_folds(X[:, 0].astype(int)):
                pred[va] = make().fit(X[tr], P[tr]).predict(X[va])
            np.save(path, pred)
        out[name] = np.load(path)
    return out


# daily revenue of planning on pred, stored energy carried between days
def simulate(pred, prices, lossy, delta=None):
    s, rev = B.S_MAX, np.zeros(len(prices))
    for i in range(len(prices)):
        p = solve_schedule(pred[i], s, lossy, None if delta is None else delta[i])
        assert B.is_feasible(p, s, lossy), f"infeasible schedule on day {i}"
        rev[i] = B.revenue(p, prices[i])
        s = B.trajectory(p, s, lossy)[-1]
    return rev


def main():
    cfg = load_config()
    X, P = build_dataset()
    oof = walk_forward(X, P, "--refit" in sys.argv)
    folds = month_folds(X[:, 0].astype(int))
    va = np.arange(FIRST_VAL_ROW, len(X))
    rows = {"7-day mean of past prices (reference)": X[:, SL_PAST_PR].reshape(len(X), 7, 24).mean(1), **oof}
    rows["linear pair 2/3 + forest 1/3 (no net)"] = (oof["spo_lossless"] + oof["spo_lossy"] + oof["forest"]) / 3
    rows["blend of the three methods"] = mix = blend(oof)
    # robust-LP error radius per fold, from earlier folds only (the first borrows its own)
    sc = scales(X)[1]
    resid = np.abs(P - mix) / sc[:, None]
    unit = np.zeros(P.shape)
    for k, (_, v) in enumerate(folds):
        unit[v] = resid[np.concatenate([f[1] for f in folds[:k]]) if k else v].mean(0)
    daily = {(n, l): simulate(f[va], P[va], l) for n, f in rows.items() for l in (False, True)}
    for l, kappa in ((False, cfg["kappa_lossless"]), (True, cfg["kappa_lossy"])):
        delta = kappa * sc[va, None] * unit[va] if kappa > 0 else None
        daily["blend, deployed scheduler", l] = simulate(mix[va], P[va], l, delta)
    ref = next(iter(rows))
    print(f"walk-forward, {len(va)} days, total revenue in dollars\n{'forecast':40s} {'lossless':>16s} {'lossy':>16s}")
    for n in list(rows) + ["blend, deployed scheduler"]:
        cells = []
        for l in (False, True):
            # standard error of the gap to the reference row
            se = (daily[n, l] - daily[ref, l]).std(ddof=1) * np.sqrt(len(va))
            cells.append(f"{daily[n, l].sum():,.0f}" + (f" ± {se:,.0f}" if se > 0 else ""))
        print(f"{n:40s} {cells[0]:>16s} {cells[1]:>16s}")


if __name__ == "__main__":
    main()
