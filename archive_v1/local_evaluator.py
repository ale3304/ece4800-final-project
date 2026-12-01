"""Local stand-in for the Gradescope evaluator (assignment Section 5).

Calls the submitted schedule_lossless / schedule_lossy functions day by day with the
evaluator's 9 inputs, checks shape/finiteness/feasibility, carries stored energy over,
and reports total revenue and runtime. Any failure scores -inf, like the real evaluator.

    .venv/bin/python local_evaluator.py --battery lossy --month 7      # one month
    .venv/bin/python local_evaluator.py --battery both                 # the whole year

Note: the final models are trained on the whole year, so these numbers are in-sample;
use the CV report from train_dfl.py (results/) for out-of-sample performance.
"""

import argparse
import time

import numpy as np

from battery import S_MAX, T, etas, is_feasible, storage_path
from schedule_lossless import schedule_lossless
from schedule_lossy import schedule_lossy
from split_data import load_dataset


def evaluate(fn, lossy, data, days):
    e_in, e_out = etas(lossy)
    s, total, D, t0 = S_MAX, 0.0, len(days), time.time()
    for k, i in enumerate(days):
        out = fn(int(data["month"][i]), int(data["day"][i]), int(data["weekday"][i]), s, D - 1 - k,
                 data["net_load_forecast"][i].reshape(T, 1), data["past_net_load_forecasts"][i],
                 data["past_realized_net_load"][i], data["past_realized_da_prices"][i])
        p = np.asarray(out, float)
        if p.shape not in ((T, 1), (T,)) or not is_feasible(p.ravel(), s, e_in, e_out):
            return -np.inf, time.time() - t0, f"invalid/infeasible output on day index {i}"
        total += float(-data["price"][i] @ p.ravel())
        s = storage_path(p.ravel(), s, e_in, e_out)[-1]
    return total, time.time() - t0, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battery", choices=["lossless", "lossy", "both"], default="both")
    ap.add_argument("--month", type=int, help="evaluate one calendar month only")
    args = ap.parse_args()
    data = load_dataset()
    days = np.arange(len(data["month"]))
    if args.month:
        days = days[data["month"] == args.month]
    fns = {"lossless": (schedule_lossless, False), "lossy": (schedule_lossy, True)}
    for name in (["lossless", "lossy"] if args.battery == "both" else [args.battery]):
        fn, lossy = fns[name]
        rev, secs, msg = evaluate(fn, lossy, data, days)
        print(f"{name:>8}: revenue ${rev:,.0f} over {len(days)} days, "
              f"{secs:.1f}s ({1000 * secs / len(days):.0f} ms/day), {msg}")


if __name__ == "__main__":
    main()
