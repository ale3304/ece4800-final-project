# Walk-forward validation: each month from April is forecast by models fitted on the days
# before it, and the 275 validation days are run as one closed loop.
#   python validate.py [--refit]
import os
import sys
import numpy as np

from ess import battery as B
from ess.data import ROOT, build_dataset, load_config, SL_PAST_PR
from ess.forest import Forest
from ess.mlp import MLP
from ess.optimize import solve_schedule

FIRST_VAL_ROW = 91          # April 1
OOF = os.path.join(ROOT, "results", "oof")


def models(cfg):
    return {"mlp_lossless": lambda: MLP(lossy=False, **cfg["mlp"]),
            "mlp_lossy": lambda: MLP(lossy=True, **cfg["mlp"]),
            "forest": lambda: Forest(cfg["seed"], **cfg["forest"])}


# deployed forecast: net pair and forest weighted by "blend" in config.json (the two nets average first)
def blend(f, w=None):
    w = load_config()["blend"] if w is None else w
    return (w["mlp"] * (f["mlp_lossless"] + f["mlp_lossy"]) / 2 + w["forest"] * f["forest"]) / (w["mlp"] + w["forest"])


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
def simulate(pred, prices, lossy):
    s, rev = B.S_MAX, np.zeros(len(prices))
    for i in range(len(prices)):
        p = solve_schedule(pred[i], s, lossy)
        assert B.is_feasible(p, s, lossy), f"infeasible schedule on day {i}"
        rev[i] = B.revenue(p, prices[i])
        s = B.trajectory(p, s, lossy)[-1]
    return rev


def main():
    X, P = build_dataset()
    oof = walk_forward(X, P, "--refit" in sys.argv)
    va = np.arange(FIRST_VAL_ROW, len(X))
    rows = {"7-day mean of past prices (reference)": X[:, SL_PAST_PR].reshape(len(X), 7, 24).mean(1), **oof}
    rows["net pair and forest, weighted (deployed)"] = blend(oof)
    daily = {(n, lossy): simulate(f[va], P[va], lossy) for n, f in rows.items() for lossy in (False, True)}
    ref = next(iter(rows))
    print(f"walk-forward, {len(va)} days, total revenue in dollars\n{'forecast':40s} {'lossless':>16s} {'lossy':>16s}")
    for n in rows:
        cells = []
        for lossy in (False, True):
            # standard error of the gap to the reference row
            se = (daily[n, lossy] - daily[ref, lossy]).std(ddof=1) * np.sqrt(len(va))
            cells.append(f"{daily[n, lossy].sum():,.0f}" + (f" ± {se:,.0f}" if se > 0 else ""))
        print(f"{n:40s} {cells[0]:>16s} {cells[1]:>16s}")


if __name__ == "__main__":
    main()
