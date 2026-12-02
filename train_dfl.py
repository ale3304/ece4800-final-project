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
     where w*(.) is the battery schedule optimal for the given prices. Each training day
     gets a random initial energy in [0, S_MAX] (the evaluator carries energy over between
     days) and the same value for leftover energy that the scheduler uses at run time.
     Only 432 weights are trained (hour h uses its own hourly inputs plus the day-level
     inputs; see hour_mask). We use Adam on mini-batches with weight decay towards the warm start. To reduce noise,
     the weights are averaged over the last half of training and over N_SEEDS runs.
     LR, decay, epochs and averaging were fixed by an experiment scored on the final
     model's inner validation months (Feb, May, Aug, Nov).
  4. Nested CV (split_data.nested_split). Each month is the test month once. Using only
     the remaining days, four inner validation months choose ridge lambda (MSE) and, by
     revenue, q and warm start; then refit on all remaining days and score
     the test month once. Every warm start is also reported as its own arm.
  5. Final model: exactly the same select-then-fit procedure applied to all 366 days.

Usage:
    .venv/bin/python train_dfl.py --battery both            # CV report + final models
    .venv/bin/python train_dfl.py --battery lossy --months 4  # quick check, saves nothing
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from battery import S_MAX, etas, perfect_foresight_revenue, solve_relaxed, terminal_value
from dfl_core import MODEL_DIR, features_from_dataset, predict, rollout, schedule_day
from split_data import load_dataset, nested_split

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

RIDGE_LAMS = [1.0, 10.0, 100.0, 1000.0]
Q_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75]
EPOCHS = 80           # the returned weights are the mean over the last half of these
N_SEEDS = 5           # and over this many independent runs
LR = 0.02
BATCH = 32
WEIGHT_DECAY = 1e-3   # pulls W back towards the warm start


def hour_mask():
    """Which weights may be nonzero: hour h uses only hour h's hourly features (7 groups of 24)
    plus the day-level features (the last 10). 432 weights instead of 4,296 (less overfitting)."""
    M = np.ones((178, 24))
    M[:168] = np.tile(np.eye(24), (7, 1))
    return M


MASK = hour_mask()
SEED = 0


# ----------------------------------------------------------------------------- models
def fit_ridge(X, Y, lam):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    b = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - b))
    return {"W": W, "b": b, "mu": mu, "sd": sd}


def naive_like(ridge):
    """Naive forecaster written in the ridge model's standardized coordinates, so SPO+
    can fine-tune it as a warm start: c_hat = yesterday's prices + learned correction."""
    W = np.zeros_like(ridge["W"])
    W[72:96] = np.diag(ridge["sd"][72:96])
    return {"W": W, "b": ridge["mu"][72:96].copy(), "mu": ridge["mu"], "sd": ridge["sd"]}


def with_q(params, q):
    return {**params, "q": np.float64(q)}


def train_spo(params0, X, Y, past_pr, lossy, q, rng):
    """One SPO+ run with Adam. Returns (W, b) averaged over the last half of the epochs."""
    e_in, e_out = etas(lossy)
    Z = (X - params0["mu"]) / params0["sd"]
    W0 = params0["W"]
    W, b = W0.copy(), params0["b"].copy()
    v = np.array([terminal_value(pp, q, lossy, 1) for pp in past_pr])
    mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
    sum_W, sum_b = np.zeros_like(W), np.zeros_like(b)
    N = len(Y)
    for ep in range(EPOCHS):
        for batch in np.array_split(rng.permutation(N), max(1, N // BATCH)):
            Zb, Yb, v_batch = Z[batch], Y[batch], v[batch]
            s0 = rng.uniform(0.0, S_MAX, len(batch))
            C = Zb @ W + b
            w_true = solve_relaxed(Yb, s0, v_batch, e_in, e_out)
            w_spo = solve_relaxed(2 * C - Yb, s0, v_batch, e_in, e_out)
            G = 2 * (w_true - w_spo) / len(batch)
            gW = (Zb.T @ G + WEIGHT_DECAY * (W - W0)) * MASK
            gb = G.sum(0)
            step += 1
            for P, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= beta1; m += (1 - beta1) * g
                vv *= beta2; vv += (1 - beta2) * g * g
                P -= LR * (m / (1 - beta1 ** step)) / (np.sqrt(vv / (1 - beta2 ** step)) + eps)
        if ep >= EPOCHS // 2:
            sum_W += W
            sum_b += b
    n_avg = EPOCHS - EPOCHS // 2
    return sum_W / n_avg, sum_b / n_avg


def train_avg(params0, X, Y, past_pr, lossy, q, seed):
    """Mean of N_SEEDS runs. The model is linear, so this equals averaging their forecasts."""
    runs = [train_spo(params0, X, Y, past_pr, lossy, q, np.random.default_rng([*seed, k]))
            for k in range(N_SEEDS)]
    W, b = (np.mean(x, axis=0) for x in zip(*runs))
    return with_q({**params0, "W": W, "b": b}, q)


# ----------------------------------------------------------------------------- selection
def revenue(params, data, days, lossy):
    return rollout(partial(schedule_day, params, lossy), data, days, lossy)


def warm_start(kind, ridge):
    return ridge if kind == "ridge" else naive_like(ridge)


def select_and_fit(data, X, pool, inner, lossy, seed):
    """Choose settings on the inner validation months, then refit on the whole pool."""
    Y, PP = data["price"], data["past_realized_da_prices"]
    score = lambda prm, days: revenue(prm, data, days, lossy).sum()
    mse = {lam: sum(((predict(fit_ridge(X[tr], Y[tr], lam), X[va]) - Y[va]) ** 2).sum()
                    for tr, va in inner) for lam in RIDGE_LAMS}
    lam = min(mse, key=mse.get)
    ridges = [fit_ridge(X[tr], Y[tr], lam) for tr, _ in inner]
    ridge_pool = fit_ridge(X[pool], Y[pool], lam)

    arms, info = {}, {"lam": lam, "starts": {}}
    for si, kind in enumerate(("ridge", "naive")):
        q_rev = {q: sum(score(with_q(warm_start(kind, r), q), va)
                        for r, (_, va) in zip(ridges, inner)) for q in Q_GRID}
        q = max(q_rev, key=q_rev.get)
        rev = sum(score(train_avg(warm_start(kind, r), X[tr], Y[tr], PP[tr], lossy, q,
                                  [seed, si, j]), va)
                  for j, (r, (tr, va)) in enumerate(zip(ridges, inner)))
        base = with_q(warm_start(kind, ridge_pool), q)
        trained = bool(rev > q_rev[q])                  # otherwise keep the warm start unchanged
        fit = train_avg(base, X[pool], Y[pool], PP[pool], lossy, q, [seed, si, 99]) if trained else base
        arms["mse_ridge" if kind == "ridge" else "naive"] = base
        arms["dfl_from_" + kind] = fit
        info["starts"][kind] = {"q": q, "trained": trained, "inner_rev": max(rev, q_rev[q]),
                                "inner_rev_start": q_rev[q], "q_rev": q_rev}
    info["start"] = max(info["starts"], key=lambda k: info["starts"][k]["inner_rev"])
    arms["dfl_selected"] = arms["dfl_from_" + info["start"]]
    return arms, info


def run_fold(job):
    """job = (test month or None for the final model, battery)."""
    month, battery = job
    lossy = battery == "lossy"
    data = load_dataset()
    X = features_from_dataset(data, np.arange(len(data["month"])))
    pool, test, inner = nested_split(data["month"], month)
    arms, info = select_and_fit(data, X, pool, inner, lossy, SEED + (month or 0))
    if month is None:
        return arms, info
    Y = data["price"][test]
    info.update(
        test_month=month,
        test_daily={k: revenue(p, data, test, lossy).tolist() for k, p in arms.items()},
        test_rmse={k: float(np.sqrt(((predict(p, X[test]) - Y) ** 2).mean()))
                   for k, p in arms.items()},
        perfect_foresight=perfect_foresight_revenue(Y, lossy))
    return info


# ----------------------------------------------------------------------------- reporting
ARMS = ["naive", "mse_ridge", "dfl_from_ridge", "dfl_from_naive", "dfl_selected"]


def summarize(battery, cv):
    out = [f"\n=== {battery}: nested CV, test-month revenue ($) ===",
           "month " + " ".join(f"{a:>15}" for a in ARMS) + f" {'bound':>9}   lam start  q    trained"]
    rev = {a: np.array([sum(r["test_daily"][a]) for r in cv]) for a in ARMS}
    bound = np.array([r["perfect_foresight"] for r in cv])
    for i, r in enumerate(cv):
        s = r["starts"][r["start"]]
        out.append(f"{r['test_month']:>5} " + " ".join(f"{rev[a][i]:>15.0f}" for a in ARMS)
                   + f" {bound[i]:>9.0f}  {r['lam']:>4.0f} {r['start']} {s['q']:.2f} {s['trained']}")
    out.append("total " + " ".join(f"{rev[a].sum():>15.0f}" for a in ARMS) + f" {bound.sum():>9.0f}")
    out.append("% bnd " + " ".join(f"{100 * rev[a].sum() / bound.sum():>15.2f}" for a in ARMS))
    out.append("RMSE  " + " ".join(f"{np.mean([r['test_rmse'][a] for r in cv]):>15.2f}" for a in ARMS)
               + "  (mean of months)")
    out.append("paired differences: total $, months won/tied/lost, 95% month-bootstrap interval")
    draw = np.random.default_rng(SEED).integers(0, len(cv), (10000, len(cv)))
    for a, b in (("dfl_from_ridge", "mse_ridge"), ("dfl_from_naive", "naive"),
                 ("dfl_selected", "mse_ridge"), ("dfl_selected", "naive")):
        d = rev[a] - rev[b]
        lo, hi = np.percentile(d[draw].sum(1), [2.5, 97.5])
        won, lost = int((d > 0.5).sum()), int((d < -0.5).sum())
        out.append(f"  {a:>14} - {b:<9}: {d.sum():>7.0f}  {won}/{len(d) - won - lost}/{lost}"
                   f"  [{lo:.0f}, {hi:.0f}]")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battery", choices=["lossless", "lossy", "both"], default="both")
    ap.add_argument("--months", type=int, nargs="*", help="quick check: only these test months "
                    "(prints only; does not touch results/ or models/)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    batteries = ["lossless", "lossy"] if args.battery == "both" else [args.battery]
    for battery in batteries:
        t0 = time.time()
        jobs = [(m, battery) for m in (args.months or [*range(1, 13), None])]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(run_fold, jobs))
        if args.months:
            print(summarize(battery, res))
            continue
        *cv, (arms, final) = res
        s = final["starts"][final["start"]]
        text = summarize(battery, cv) + (
            f"\nfinal model: start={final['start']} lam={final['lam']} q={s['q']}"
            f" trained={s['trained']}\ntime {time.time() - t0:.0f}s")
        print(text, flush=True)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, f"cv_{battery}.json"), "w") as fh:
            json.dump({"cv": cv, "final": final}, fh, indent=1)
        with open(os.path.join(RESULTS_DIR, f"summary_{battery}.txt"), "w") as fh:
            fh.write(text + "\n")
        np.savez(os.path.join(MODEL_DIR, f"dfl_{battery}.npz"), **arms["dfl_selected"])


if __name__ == "__main__":
    main()
