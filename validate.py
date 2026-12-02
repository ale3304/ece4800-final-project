"""Walk-forward validation: closed-loop revenue of each forecaster on days it was not fitted on.

    python validate.py            # table from cached forecasts (fits what is missing)
    python validate.py --refit    # refit every model

Split. Days are in chronological order and neighbouring days are strongly correlated, so a
random K-fold split would let a model train on days after the ones it is tested on.
Instead January-March is always training data and each later calendar month is forecast by
models fitted only on the days before it (expanding window, one day dropped at the
boundary). That gives 275 validation days, April-December.

Scoring. The validation days are run as ONE closed loop under the true battery dynamics:
the battery starts full and stored energy carries from day to day, as in the evaluator.
`±` is one standard error of a row's gap to the reference row, from the daily differences.
Out-of-fold forecasts are cached in results/oof/ (train.py uses them for the error radius).
"""
import os
import sys
import numpy as np

from ess import battery as B
from ess.data import ROOT, build_dataset, load_config, SL_PAST_PR
from ess.features import scales
from ess.forest import Forest
from ess.linear import LinearCorrector
from ess.optimize import solve_schedule

FIRST_VAL_ROW = 91          # April 1: the first three months are always training data
OOF = os.path.join(ROOT, "results", "oof")


def models(cfg):
    """The forecasters to validate, by name."""
    return {"spo_lossless": lambda: LinearCorrector(lossy=False, **cfg["linear"]),
            "spo_lossy": lambda: LinearCorrector(lossy=True, **cfg["linear"]),
            "forest": lambda: Forest(cfg["seed"], **cfg["forest"])}


def month_folds(months, first=FIRST_VAL_ROW):
    """List of (train_rows, val_rows), one fold per calendar month from row `first` on."""
    folds, start = [], first
    while start < len(months):
        end = start
        while end < len(months) and months[end] == months[start]:
            end += 1
        folds.append((np.arange(0, start - 1), np.arange(start, end)))
        start = end
    return folds


def walk_forward(X, P, refit=False):
    """Out-of-fold forecasts {name: N x 24}; NaN on the rows that are never validated."""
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


def simulate(pred, prices, lossy, delta=None):
    """Daily revenue of planning on `pred` over consecutive days (delta: per-day error radius)."""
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
    rows["blend of the three"] = blend = np.mean(list(oof.values()), axis=0)
    # error radius of the robust LP for each fold: residuals of EARLIER folds only (the first
    # fold has none and borrows its own)
    sc = scales(X)[1]
    resid = np.abs(P - blend) / sc[:, None]
    unit = np.zeros(P.shape)
    for k, (_, v) in enumerate(folds):
        unit[v] = resid[np.concatenate([f[1] for f in folds[:k]]) if k else v].mean(0)
    daily = {(n, l): simulate(f[va], P[va], l) for n, f in rows.items() for l in (False, True)}
    for l, kappa in ((False, cfg["kappa_lossless"]), (True, cfg["kappa_lossy"])):
        delta = kappa * sc[va, None] * unit[va] if kappa > 0 else None
        daily["blend, deployed scheduler", l] = simulate(blend[va], P[va], l, delta)
    ref = next(iter(rows))
    print(f"walk-forward, {len(va)} days, total revenue in dollars\n{'forecast':40s} {'lossless':>16s} {'lossy':>16s}")
    for n in list(rows) + ["blend, deployed scheduler"]:
        cells = []
        for l in (False, True):
            se = (daily[n, l] - daily[ref, l]).std(ddof=1) * np.sqrt(len(va))
            cells.append(f"{daily[n, l].sum():,.0f}" + (f" ± {se:,.0f}" if se > 0 else ""))
        print(f"{n:40s} {cells[0]:>16s} {cells[1]:>16s}")


if __name__ == "__main__":
    main()
