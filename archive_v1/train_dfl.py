"""Approach 2: predict-then-optimize, trained for scheduling revenue (decision-focused).

Pipeline
  1. Linear price predictor  c_hat = W z + b  on standardized features (dfl_core.features).
  2. Warm start: either ridge regression on prices (MSE; this is also the approach-1
     baseline) or the naive "today = yesterday's prices" forecaster; chosen on validation.
  3. Decision-focused fine-tuning with the SPO+ loss (Elmachtoub & Grigas, ref [3]):
         l(c_hat, c) = max_w (c - 2 c_hat)^T w + 2 c_hat^T w*(c) - z*(c)
     a convex surrogate of regret (revenue lost by scheduling with c_hat instead of c).
     Its subgradient only needs two LP solves per day:
         dl/dc_hat = 2 (w*(c) - w*(2 c_hat - c)),
     where w*(.) is the battery schedule optimal for the given prices.  We minimise
         SPO+ + alpha * MSE      (alpha keeps price forecasts on a sensible scale)
     with Adam on mini-batches. Each training day gets a random initial energy in
     [0, S_MAX] (the evaluator carries energy over between days) and the same terminal
     value for leftover energy that the scheduler uses at run time.
  4. Model selection by blocked monthly CV (split_data.py): per fold, ridge lambda by
     val-month MSE, warm start, terminal-value quantile q and (alpha, epoch) by val-month revenue
     from an evaluator-style rollout; the fold's test month is only used for reporting.
  5. Final model: retrain on all 366 days with the hyperparameters most often chosen
     across folds; saved to models/dfl_<battery>.npz for schedule_<battery>.py.

Usage:
    .venv/bin/python train_dfl.py --battery both            # CV report + final models
    .venv/bin/python train_dfl.py --battery lossy --folds 3   # quick check on fold 3 only
"""

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from battery import (S_MAX, etas, is_feasible, perfect_foresight_revenue, solve_relaxed,
                     storage_path, terminal_value)
from dfl_core import MODEL_DIR, features_from_dataset, predict, schedule_day
from split_data import load_dataset, load_folds

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

RIDGE_LAMS = [1.0, 10.0, 100.0, 1000.0]
Q_GRID = [0.25, 0.5, 0.75]
ALPHAS = [0.0, 0.05, 0.5]
EPOCHS = 40
EVAL_EVERY = 4
LR = 0.02
BATCH = 32
WEIGHT_DECAY = 1e-3   # pulls W back towards the ridge warm start
SEED = 0


# ----------------------------------------------------------------------------- models
def fit_ridge(X, Y, lam):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    b = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - b))
    return {"W": W, "b": b, "mu": mu, "sd": sd}


def naive_params(n_features):
    """'Today's prices = yesterday's prices' (feature block 3 = yesterday's prices)."""
    W = np.zeros((n_features, 24))
    W[72:96] = np.eye(24)
    return {"W": W, "b": np.zeros(24), "mu": np.zeros(n_features), "sd": np.ones(n_features)}


def naive_like(ridge):
    """Naive forecaster written in the ridge model's standardized coordinates, so SPO+
    can fine-tune it as a warm start: c_hat = yesterday's prices + learned correction."""
    W = np.zeros_like(ridge["W"])
    W[72:96] = np.diag(ridge["sd"][72:96])
    return {"W": W, "b": ridge["mu"][72:96].copy(), "mu": ridge["mu"], "sd": ridge["sd"]}


def with_q(params, q):
    return {**params, "q": np.float64(q)}


def train_spo(params0, X, Y, past_pr, lossy, q, alpha, epochs, rng, val_fn=None):
    """SPO+ (+ alpha*MSE) fine-tuning with Adam. Returns [(epoch, val, params)]."""
    e_in, e_out = etas(lossy)
    mu, sd = params0["mu"], params0["sd"]
    Z = (X - mu) / sd
    W0 = params0["W"].copy()
    W, b = params0["W"].copy(), params0["b"].copy()
    v = np.array([terminal_value(pp, q, lossy, 1) for pp in past_pr])
    mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
    snap = lambda: with_q({"W": W.copy(), "b": b.copy(), "mu": mu, "sd": sd}, q)
    hist = [(0, val_fn(snap()) if val_fn else None, snap())]
    N = len(Y)
    for ep in range(1, epochs + 1):
        for batch in np.array_split(rng.permutation(N), max(1, N // BATCH)):
            Zb, Yb, vb_ = Z[batch], Y[batch], v[batch]
            s0 = rng.uniform(0.0, S_MAX, len(batch))
            C = Zb @ W + b
            w_true = solve_relaxed(Yb, s0, vb_, e_in, e_out)
            w_spo = solve_relaxed(2 * C - Yb, s0, vb_, e_in, e_out)
            G = (2 * (w_true - w_spo) + alpha * 2 * (C - Yb)) / len(batch)
            gW = Zb.T @ G + WEIGHT_DECAY * (W - W0)
            gb = G.sum(0)
            step += 1
            for P, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= beta1; m += (1 - beta1) * g
                vv *= beta2; vv += (1 - beta2) * g * g
                P -= LR * (m / (1 - beta1 ** step)) / (np.sqrt(vv / (1 - beta2 ** step)) + eps)
        if ep % EVAL_EVERY == 0 or ep == epochs:
            hist.append((ep, val_fn(snap()) if val_fn else None, snap()))
    return hist


# ----------------------------------------------------------------------------- evaluation
def rollout(params, data, days, lossy):
    """Evaluator-style run over contiguous days: start full, carry energy, score revenue."""
    e_in, e_out = etas(lossy)
    s, total, D = S_MAX, 0.0, len(days)
    for k, i in enumerate(days):
        p = schedule_day(params, lossy, data["month"][i], data["day"][i], data["weekday"][i],
                         s, D - 1 - k, data["net_load_forecast"][i],
                         data["past_net_load_forecasts"][i], data["past_realized_net_load"][i],
                         data["past_realized_da_prices"][i])
        if not is_feasible(p, s, e_in, e_out):
            raise RuntimeError(f"infeasible schedule on day index {i}")
        total += float(-data["price"][i] @ p)
        s = storage_path(p, s, e_in, e_out)[-1]
    return total


def run_fold(job):
    k, battery = job
    lossy = battery == "lossy"
    data, fold = load_dataset(), load_folds()[k]
    tr, va, te = (np.array(fold[s]) for s in ("train", "val", "test"))
    X = features_from_dataset(data, np.arange(len(data["month"])))
    Y, PP = data["price"], data["past_realized_da_prices"]
    rng = np.random.default_rng(SEED + k)
    t0 = time.time()

    # 1) ridge warm start (= approach-1 MSE model): lambda by validation MSE
    mse = {lam: float(np.mean((predict(fit_ridge(X[tr], Y[tr], lam), X[va]) - Y[va]) ** 2))
           for lam in RIDGE_LAMS}
    lam = min(mse, key=mse.get)
    ridge = fit_ridge(X[tr], Y[tr], lam)

    # 2) warm starts: the ridge MSE model and the naive "yesterday's prices" forecaster.
    #    For each, terminal-value quantile q by validation revenue, then 3) SPO+
    #    fine-tuning; (start, q, alpha, epoch) chosen by validation revenue.
    val_fn = lambda prm: rollout(prm, data, va, lossy)
    starts = {"ridge": ridge, "naive": naive_like(ridge)}
    best, curves, q_rev = None, {}, {}
    for name, p0 in starts.items():
        q_rev[name] = {q: val_fn(with_q(p0, q)) for q in Q_GRID}
        q = max(q_rev[name], key=q_rev[name].get)
        if best is None or q_rev[name][q] > best[0]:
            best = (q_rev[name][q], name, q, None, 0, with_q(p0, q))   # epoch 0 = no DFL
        for alpha in ALPHAS:
            hist = train_spo(p0, X[tr], Y[tr], PP[tr], lossy, q, alpha, EPOCHS, rng, val_fn)
            curves[f"{name}/{alpha}"] = [(ep, val) for ep, val, _ in hist]
            for ep, val, prm in hist[1:]:
                if val > best[0]:
                    best = (val, name, q, alpha, ep, prm)
    val_best, start, q, alpha, epoch, dfl = best
    q_mse = max(q_rev["ridge"], key=q_rev["ridge"].get)
    q_naive = max(q_rev["naive"], key=q_rev["naive"].get)

    # 4) test-month report (test days never touched above)
    res = {
        "fold": k, "test_month": fold["test_month"], "val_month": fold["val_month"],
        "lam": lam, "start": start, "q": q, "alpha": alpha, "epoch": epoch,
        "val_mse_by_lam": mse, "val_rev_by_q": q_rev, "val_curves": curves,
        "test": {
            "naive": rollout(with_q(naive_params(X.shape[1]), q_naive), data, te, lossy),
            "mse_ridge": rollout(with_q(ridge, q_mse), data, te, lossy),
            "dfl": rollout(dfl, data, te, lossy),
            "perfect_foresight": perfect_foresight_revenue(Y[te], lossy),
        },
        "test_price_rmse": {
            "mse_ridge": float(np.sqrt(np.mean((predict(ridge, X[te]) - Y[te]) ** 2))),
            "dfl": float(np.sqrt(np.mean((predict(dfl, X[te]) - Y[te]) ** 2))),
        },
        "seconds": time.time() - t0,
    }
    return res


# ----------------------------------------------------------------------------- final model
def train_final(battery, cv):
    lossy = battery == "lossy"
    data = load_dataset()
    idx = np.arange(len(data["month"]))
    X, Y = features_from_dataset(data, idx), data["price"]
    mode = lambda key: Counter(r[key] for r in cv).most_common(1)[0][0]
    lam, start = mode("lam"), mode("start")
    cv = [r for r in cv if r["start"] == start]
    q = mode("q")
    dfl_folds = [r for r in cv if r["alpha"] is not None]
    if len(dfl_folds) * 2 < len(cv):   # most folds preferred the ridge warm start
        alpha, epochs = None, 0
    else:
        alpha = Counter(r["alpha"] for r in dfl_folds).most_common(1)[0][0]
        epochs = int(np.median([r["epoch"] for r in dfl_folds]))
    p0 = fit_ridge(X, Y, lam)
    if start == "naive":
        p0 = naive_like(p0)
    params = with_q(p0, q)
    if epochs > 0:
        rng = np.random.default_rng(SEED)
        params = train_spo(p0, X, Y, data["past_realized_da_prices"], lossy, q, alpha,
                           epochs, rng)[-1][2]
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"dfl_{battery}.npz")
    np.savez(path, **params, lam=lam, alpha=-1.0 if alpha is None else alpha, epochs=epochs)
    return {"lam": lam, "start": start, "q": q, "alpha": alpha, "epochs": epochs,
            "path": path}


def summarize(battery, cv):
    print(f"\n=== {battery}: test-month revenue ($), each month held out in turn ===")
    print(f"{'month':>5} {'naive':>9} {'MSE':>9} {'DFL':>9} {'oracle':>9} {'DFL%':>6}"
          f"  lam start    q  alpha ep")
    tot = Counter()
    for r in sorted(cv, key=lambda r: r["test_month"]):
        t = r["test"]
        tot.update(t)
        print(f"{r['test_month']:>5} {t['naive']:>9.0f} {t['mse_ridge']:>9.0f} {t['dfl']:>9.0f}"
              f" {t['perfect_foresight']:>9.0f} {100 * t['dfl'] / t['perfect_foresight']:>5.1f}%"
              f" {r['lam']:>5.0f} {r['start']:>5} {r['q']:.2f}  {str(r['alpha']):>5} {r['epoch']:>2}")
    print(f"{'total':>5} {tot['naive']:>9.0f} {tot['mse_ridge']:>9.0f} {tot['dfl']:>9.0f}"
          f" {tot['perfect_foresight']:>9.0f} {100 * tot['dfl'] / tot['perfect_foresight']:>5.1f}%")
    for name in ("naive", "mse_ridge", "dfl"):
        print(f"  {name:>9}: {100 * tot[name] / tot['perfect_foresight']:.1f}% of perfect foresight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battery", choices=["lossless", "lossy", "both"], default="both")
    ap.add_argument("--folds", type=int, nargs="*", help="fold indices (default: all 12)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-final", action="store_true", help="skip training the final model")
    args = ap.parse_args()

    batteries = ["lossless", "lossy"] if args.battery == "both" else [args.battery]
    folds = args.folds if args.folds else list(range(len(load_folds())))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for battery in batteries:
        t0 = time.time()
        with ProcessPoolExecutor(args.workers) as ex:
            cv = list(ex.map(run_fold, [(k, battery) for k in folds]))
        with open(os.path.join(RESULTS_DIR, f"cv_{battery}.json"), "w") as fh:
            json.dump(cv, fh, indent=1)
        summarize(battery, cv)
        print(f"  CV time {time.time() - t0:.0f}s")
        if not args.no_final and len(folds) == len(load_folds()):
            print("  final model:", train_final(battery, cv))


if __name__ == "__main__":
    main()
