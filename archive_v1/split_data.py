"""Build day-level samples and leakage-safe blocked time-series CV folds.

Each sample is ONE trading day, with exactly the inputs the evaluator passes to
schedule_lossless / schedule_lossy (Section 3 of the assignment):
    month, day, weekday, net_load_forecast (24,),
    past_net_load_forecasts (24, 7), past_realized_net_load (24, 7),
    past_realized_da_prices (24, 7)      # column 0 = yesterday ... column 6 = 7 days ago
and the target = that day's realized DA prices (24,).
The day's realized net load is stored for analysis only; it must NOT be a model input.

Split method: blocked k-fold by calendar month with an embargo gap.
  * test  = one whole calendar month (contiguous, so you can simulate the evaluator
            with state-of-charge carried over day to day).
  * val   = the preceding calendar month (for early stopping / hyperparameters,
            e.g. epochs, learning rate, MSE-vs-regret weight in decision-focused training).
  * train = all remaining days, EXCEPT the `gap` days right after each held-out block,
            because those days' 7-day lag inputs contain held-out realized prices.

Usage:
    .venv/bin/python split_data.py            # writes splits/dataset.npz and splits/folds.json

In model code:
    from split_data import load_dataset, load_folds
    data = load_dataset();  folds = load_folds()
    f = folds[0]; Xtr_prices = data["past_prices"][f["train"]]  ...
"""

import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "splits")
LAGS = 7
T = 24
GAP = 7  # embargo length in days = number of lag days in the inputs


def _read_hourly(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) % T:
        raise ValueError(f"{path}: {len(rows)} rows is not a multiple of {T}")
    n = len(rows) // T
    col = lambda k, typ=float: np.array([typ(r[k]) for r in rows]).reshape(n, T)
    hours = col("hour", int)
    if not (hours == np.arange(1, T + 1)).all():
        raise ValueError(f"{path}: hours are not 1..24 within each day")
    return {
        "month": col("month", int)[:, 0],
        "day": col("day_of_month", int)[:, 0],
        "weekday": col("day_of_week", int)[:, 0],
        "forecast": col("da_net_load_forecast_mw"),
        "net_load": col("realized_net_load_mw"),
        "price": col("da_price_usd_per_mwh"),
    }


def build_dataset(hist_path=None, train_path=None):
    hist_path = hist_path or os.path.join(HERE, "initial_history.csv")
    train_path = train_path or os.path.join(HERE, "training_data.csv")
    h, d = _read_hourly(hist_path), _read_hourly(train_path)
    if len(h["month"]) != LAGS:
        raise ValueError(f"expected {LAGS} history days, got {len(h['month'])}")
    a = {k: np.concatenate([h[k], d[k]]) for k in h}  # history days first, chronological

    # weekday must advance by one each day (1=Sun..7=Sat): catches missing/duplicated days
    wd = a["weekday"]
    if not ((wd[1:] - wd[:-1]) % 7 == 1).all():
        raise ValueError("days are not consecutive (weekday sequence breaks)")

    idx = np.arange(LAGS, len(wd))  # one sample per training day
    # past windows: shape (N, 24, 7), column 0 = yesterday, column 6 = 7 days ago
    past = lambda x: np.stack([x[i - LAGS:i][::-1].T for i in idx])
    return {
        "month": a["month"][idx],
        "day": a["day"][idx],
        "weekday": a["weekday"][idx],
        "net_load_forecast": a["forecast"][idx],          # (N, 24)  input
        "past_net_load_forecasts": past(a["forecast"]),   # (N, 24, 7) input
        "past_realized_net_load": past(a["net_load"]),    # (N, 24, 7) input
        "past_realized_da_prices": past(a["price"]),      # (N, 24, 7) input
        "price": a["price"][idx],                          # (N, 24)  TARGET
        "realized_net_load": a["net_load"][idx],          # (N, 24)  NOT an input
    }


def _embargo(n, held_out, gap=GAP):
    """Days whose lag window overlaps a held-out day (the `gap` days after it)."""
    bad = np.zeros(n, bool)
    for i in np.flatnonzero(held_out):
        bad[i + 1:i + 1 + gap] = True
    return bad & ~held_out


def make_folds(month, gap=GAP, with_val=True):
    n = len(month)
    folds = []
    for m in range(1, 13):
        test = month == m
        if not test.any():
            continue
        val = (month == (m - 2) % 12 + 1) if with_val else np.zeros(n, bool)
        held = test | val
        train = ~held & ~_embargo(n, held, gap)
        folds.append({
            "test_month": m,
            "val_month": int((m - 2) % 12 + 1) if with_val else None,
            "train": np.flatnonzero(train).tolist(),
            "val": np.flatnonzero(val).tolist(),
            "test": np.flatnonzero(test).tolist(),
            "embargoed": np.flatnonzero(_embargo(n, held, gap)).tolist(),
        })
    return folds


def load_dataset(path=os.path.join(OUT_DIR, "dataset.npz")):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_folds(path=os.path.join(OUT_DIR, "folds.json")):
    with open(path) as fh:
        return json.load(fh)


def main():
    data = build_dataset()
    folds = make_folds(data["month"])

    # leakage check: no train day may have a held-out day among its 7 lag days
    for f in folds:
        held = set(f["val"]) | set(f["test"])
        for i in f["train"]:
            assert not held.intersection(range(i - LAGS, i)), (f["test_month"], i)
        assert not set(f["train"]) & held

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(OUT_DIR, "dataset.npz"), **data)
    with open(os.path.join(OUT_DIR, "folds.json"), "w") as fh:
        json.dump(folds, fh)

    n = len(data["month"])
    print(f"{n} day-samples, {data['month'][0]}/{data['day'][0]} .. "
          f"{data['month'][-1]}/{data['day'][-1]}")
    print("fold  test  val  #train  #val  #test  #embargoed")
    for k, f in enumerate(folds):
        print(f"{k:>4}  {f['test_month']:>4}  {f['val_month']:>3}  {len(f['train']):>6}"
              f"  {len(f['val']):>4}  {len(f['test']):>5}  {len(f['embargoed']):>10}")
    print(f"saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
