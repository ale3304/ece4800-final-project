"""Local stand-in for the Gradescope evaluator (assignment Section 5).

Calls the submitted schedule_lossless / schedule_lossy functions day by day with the
evaluator's 9 inputs, checks feasibility, carries stored energy over,
and reports total revenue and runtime. Any failure raises an error.

    .venv/bin/python local_evaluator.py --battery lossy --month 7      # one month
    .venv/bin/python local_evaluator.py --battery both                 # the whole year

Note: the final models are trained on the whole year, so these numbers are in-sample;
use the CV report from train_dfl.py (results/) for out-of-sample performance.
"""

import argparse
import os
import time

os.environ["DFL_STRICT"] = "1"   # any scheduler error stops the run instead of going idle

import numpy as np

from dfl_core import rollout
from schedule_lossless import schedule_lossless
from schedule_lossy import schedule_lossy
from split_data import load_dataset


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
        t0 = time.time()
        rev = rollout(fn, data, days, lossy).sum()
        secs = time.time() - t0
        print(f"{name:>8}: revenue ${rev:,.2f} over {len(days)} days, {secs:.1f}s")


if __name__ == "__main__":
    main()
