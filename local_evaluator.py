"""Local copy of the evaluator loop (handout Section 5).

    python local_evaluator.py                         # both batteries on the training year
    python local_evaluator.py --data some.csv --history hist.csv --days 60

Calls schedule_lossless / schedule_lossy exactly like Gradescope will: nine arguments,
24x7 history matrices with yesterday in column 0, stored energy carried between days,
feasibility checked under the true dynamics, run aborted on the first violation.
NOTE: on the training year this is an in-sample score (the models were fitted on these
days); use it to test plumbing, feasibility and runtime, not to estimate test revenue.
"""
import argparse
import time
import numpy as np
import pandas as pd

from ess import battery as B
from ess.data import _to_days, LAGS, DATA_DIR
import os


def run(schedule_fn, lossy, days, n_hist, n_days=None, tol=1e-9, verbose=False):
    D = len(days["month"]) - n_hist if n_days is None else n_days
    s, total, t0 = B.S_MAX, 0.0, time.time()
    for i in range(D):
        a = n_hist + i
        back = lambda arr: arr[a - LAGS:a][::-1].T.copy()
        p = schedule_fn(int(days["month"][a]), int(days["day"][a]), int(days["weekday"][a]), s, D - 1 - i,
                        days["fc"][a].reshape(24, 1).copy(), back(days["fc"]), back(days["nl"]), back(days["price"]))
        p = np.asarray(p, dtype=float)
        if p.shape not in ((24, 1), (24,)) or not np.all(np.isfinite(p)):
            return dict(ok=False, reason=f"day {i}: invalid output shape/values {p.shape}")
        p = p.ravel()
        if not B.is_feasible(p, s, lossy, tol=tol):
            return dict(ok=False, reason=f"day {i}: infeasible schedule")
        r = B.revenue(p, days["price"][a])
        total += r
        s = B.trajectory(p, s, lossy)[-1]
        if verbose:
            print(f"day {i:3d} revenue {r:8.2f} end energy {s:.3f}")
    return dict(ok=True, revenue=total, days=D, runtime_s=time.time() - t0, final_energy=s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(DATA_DIR, "training_data.csv"))
    ap.add_argument("--history", default=os.path.join(DATA_DIR, "initial_history.csv"))
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    hist, data = _to_days(pd.read_csv(args.history)), _to_days(pd.read_csv(args.data))
    days = {k: np.concatenate([hist[k], data[k]]) for k in data}
    from schedule_lossless import schedule_lossless
    from schedule_lossy import schedule_lossy
    for name, fn, lossy in (("lossless", schedule_lossless, False), ("lossy", schedule_lossy, True)):
        res = run(fn, lossy, days, len(hist["month"]), args.days, verbose=args.verbose)
        if res["ok"]:
            print(f"{name}: revenue ${res['revenue']:,.2f} over {res['days']} days, "
                  f"{res['runtime_s']:.1f}s total ({1000*res['runtime_s']/res['days']:.0f} ms/day; limit 30 s/day)")
        else:
            print(f"{name}: FAILED - {res['reason']}")
