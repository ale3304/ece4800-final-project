# Released CSVs -> one raw input vector per day, in the evaluator's layout:
# [month, day, weekday, fc(24), past_fc(7x24), past_nl(7x24), past_price(7x24)], yesterday first.
import os
import json
import numpy as np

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
    with open(os.path.join(ROOT, "config.json")) as f:
        return json.load(f)


# df: a pandas DataFrame or a dict of columns (read_csv)
def _to_days(df):
    n = len(df["hour"]) // 24
    assert len(df["hour"]) == n * 24 and (np.asarray(df["hour"]).reshape(n, 24) == np.arange(1, 25)).all()
    g = lambda c: np.asarray(df[c]).reshape(n, 24).astype(float)
    return {
        "month": g("month")[:, 0].astype(int),
        "day": g("day_of_month")[:, 0].astype(int),
        "weekday": g("day_of_week")[:, 0].astype(int),
        "fc": g("da_net_load_forecast_mw"),
        "nl": g("realized_net_load_mw"),
        "price": g("da_price_usd_per_mwh"),
    }


# CSV -> {column: array} with NumPy only, so the schedulers can read the data without pandas
def read_csv(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    return {c: a[c] for c in a.dtype.names}


# 7 days of history + the training year, as per-day arrays
def load_days(data_dir=DATA_DIR):
    hist = _to_days(read_csv(os.path.join(data_dir, "initial_history.csv")))
    train = _to_days(read_csv(os.path.join(data_dir, "training_data.csv")))
    days = {k: np.concatenate([hist[k], train[k]]) for k in train}
    days["n_hist"] = len(hist["month"])
    return days


# past_* are 24x7 with yesterday in column 0
def pack_raw(month, day, weekday, fc, past_fc, past_nl, past_pr):
    cols = lambda m: np.asarray(m, dtype=float).reshape(24, LAGS).T.ravel()
    return np.concatenate([[month, day, weekday], np.asarray(fc, dtype=float).ravel(),
                           cols(past_fc), cols(past_nl), cols(past_pr)])


# X: raw inputs (N x RAW_DIM), P: realized prices (N x 24)
def build_dataset(days=None):
    days = load_days() if days is None else days
    idx = np.arange(LAGS, len(days["month"]))
    back = lambda a, i: a[i - LAGS:i][::-1].T          # 24x7, column 0 = yesterday
    X = np.array([pack_raw(days["month"][i], days["day"][i], days["weekday"][i], days["fc"][i],
                           back(days["fc"], i), back(days["nl"], i), back(days["price"], i)) for i in idx])
    return X, days["price"][idx].copy()
