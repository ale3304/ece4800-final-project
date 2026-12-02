"""Load the released CSVs and build scheduler inputs exactly as the evaluator supplies them.

A "raw input" for trading day i is the flat vector
    [month, day, weekday, fc(24), past_fc(7*24), past_nl(7*24), past_price(7*24)]
where the past blocks are ordered most-recent-day first (yesterday, ..., seven days ago),
matching the columns of the 24x7 matrices in Section 3 of the handout. Nothing from day i
other than its DA net-load forecast is included, so no target leakage is possible.
"""
import os
import json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
LAGS = 7
RAW_DIM = 3 + 24 + 3 * LAGS * 24

# slices into the raw vector
SL_CAL = slice(0, 3)
SL_FC = slice(3, 27)
SL_PAST_FC = slice(27, 27 + 168)
SL_PAST_NL = slice(27 + 168, 27 + 336)
SL_PAST_PR = slice(27 + 336, 27 + 504)


def load_config():
    """Settings of the pipeline (config.json): seed, model hyperparameters, robustness radius."""
    with open(os.path.join(ROOT, "config.json")) as f:
        return json.load(f)


def _to_days(df):
    n = len(df) // 24
    assert len(df) == n * 24 and (df["hour"].values.reshape(n, 24) == np.arange(1, 25)).all()
    g = lambda c: df[c].values.reshape(n, 24).astype(float)
    return {
        "month": g("month")[:, 0].astype(int),
        "day": g("day_of_month")[:, 0].astype(int),
        "weekday": g("day_of_week")[:, 0].astype(int),
        "fc": g("da_net_load_forecast_mw"),
        "nl": g("realized_net_load_mw"),
        "price": g("da_price_usd_per_mwh"),
    }


def load_days(data_dir=DATA_DIR):
    """Return a dict of per-day arrays for history (7 days) + training year, plus `n_hist`."""
    hist = _to_days(pd.read_csv(os.path.join(data_dir, "initial_history.csv")))
    train = _to_days(pd.read_csv(os.path.join(data_dir, "training_data.csv")))
    days = {k: np.concatenate([hist[k], train[k]]) for k in train}
    days["n_hist"] = len(hist["month"])
    return days


def pack_raw(month, day, weekday, fc, past_fc, past_nl, past_pr):
    """Pack evaluator-style arguments (past_* are 24x7, most recent day in column 0)."""
    cols = lambda m: np.asarray(m, dtype=float).reshape(24, LAGS).T.ravel()
    return np.concatenate([[month, day, weekday], np.asarray(fc, dtype=float).ravel(),
                           cols(past_fc), cols(past_nl), cols(past_pr)])


def build_dataset(days=None):
    """X (N x RAW_DIM raw inputs) and P (N x 24 realized prices), one row per training day."""
    days = load_days() if days is None else days
    idx = np.arange(LAGS, len(days["month"]))
    back = lambda a, i: a[i - LAGS:i][::-1].T          # 24x7, column 0 = yesterday
    X = np.array([pack_raw(days["month"][i], days["day"][i], days["weekday"][i], days["fc"][i],
                           back(days["fc"], i), back(days["nl"], i), back(days["price"], i)) for i in idx])
    return X, days["price"][idx].copy()
