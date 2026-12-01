"""Turn the hourly CSVs into one example per day, and split the days for nested CV.

Each example holds the evaluator's inputs for that day (assignment Section 3) and the
day's 24 realized DA prices as the target. In the past_* arrays, column 0 is yesterday
and column 6 is seven days ago.

    .venv/bin/python split_data.py     # writes splits/dataset.npz
"""

import csv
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
    }


def _embargo(n, held_out, gap=GAP):
    """Days whose lag window overlaps a held-out day (the `gap` days after it)."""
    bad = np.zeros(n, bool)
    for i in np.flatnonzero(held_out):
        bad[i + 1:i + 1 + gap] = True
    return bad & ~held_out


def nested_split(month, test_month=None, gap=GAP):
    """Outer pool/test days plus four inner (train, val) splits for model selection.

    pool = days that are neither test days nor have test days in their 7-day inputs.
    Inner validation months are spaced three months apart to cover all seasons, and come
    only from the pool, so nothing used for selection can see the test month.
    test_month=None (final model): pool = every day, same selection procedure.
    """
    n = len(month)
    test = np.zeros(n, bool) if test_month is None else month == test_month
    pool = ~test & ~_embargo(n, test, gap)
    inner = []
    for off in (2, 5, 8, 11):
        val = pool & (month == ((test_month or 12) + off - 1) % 12 + 1)
        train = pool & ~val & ~_embargo(n, val, gap)
        inner.append((np.flatnonzero(train), np.flatnonzero(val)))
    return np.flatnonzero(pool), np.flatnonzero(test), inner


def load_dataset(path=os.path.join(OUT_DIR, "dataset.npz")):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main():
    data = build_dataset()
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(OUT_DIR, "dataset.npz"), **data)
    print(f"saved {len(data['month'])} days to {OUT_DIR}/dataset.npz")


if __name__ == "__main__":
    main()
