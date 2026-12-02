"""Shared pieces of the predict-then-optimize scheduler: features, price model, schedule.

Used both by training (train_dfl.py) and by the submitted scheduling functions, so
the features at training time are exactly the ones the evaluator's inputs produce.
Only the 9 evaluator inputs are used (never the day's realized prices/net load).
"""

import os
import sys
import traceback

import numpy as np

from battery import S_MAX, T, etas, is_feasible, solve_day, storage_path, terminal_value

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

# Turn all of the inputs of the function into features
def features(month, weekday, fc, past_fc, past_nl, past_pr):
    """Batched features. month, weekday: (N,); fc: (N,24); past_*: (N,24,7)."""
    month = np.asarray(month, float)
    weekday = np.asarray(weekday, int)
    fc = np.asarray(fc, float) / 1e4
    past_fc = np.asarray(past_fc, float) / 1e4
    past_nl = np.asarray(past_nl, float) / 1e4
    past_pr = np.asarray(past_pr, float)
    ang = 2 * np.pi * (month - 1) / 12
    fc_bias_yday = (past_fc[:, :, 0] - past_nl[:, :, 0]).mean(1, keepdims=True)
    return np.hstack([
        fc,                         # today's net-load forecast
        fc ** 2,                    # price rises convexly with net load
        fc - past_nl[:, :, 0],      # today's forecast vs yesterday's realized net load
        past_pr[:, :, 0],           # yesterday's prices
        past_pr.mean(2),            # 7-day mean price per hour
        np.median(past_pr, 2),      # 7-day median price per hour (robust to spikes)
        past_pr[:, :, 6],           # same weekday last week
        fc_bias_yday,               # yesterday's forecast bias
        np.eye(7)[weekday - 1],     # weekday one-hot
        np.sin(ang)[:, None], np.cos(ang)[:, None],
    ])


def features_from_dataset(data, idx):
    return features(data["month"][idx], data["weekday"][idx], data["net_load_forecast"][idx],
                    data["past_net_load_forecasts"][idx], data["past_realized_net_load"][idx],
                    data["past_realized_da_prices"][idx])


def predict(params, X):
    """Linear price model on standardized features: (N, F) -> (N, 24) $/MWh."""
    return ((X - params["mu"]) / params["sd"]) @ params["W"] + params["b"]


def schedule_day(params, lossy, month, day, weekday, initial_energy, days_remaining,
                 net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                 past_realized_da_prices):
    """Forecast today's prices, then optimize the battery against the forecast."""
    fc = np.asarray(net_load_forecast, float).reshape(1, T)
    pfc = np.asarray(past_net_load_forecasts, float).reshape(1, T, 7)
    pnl = np.asarray(past_realized_net_load, float).reshape(1, T, 7)
    ppr = np.asarray(past_realized_da_prices, float).reshape(1, T, 7)
    X = features([month], [weekday], fc, pfc, pnl, ppr)
    price_hat = predict(params, X)[0]
    v = terminal_value(ppr[0], float(params["q"]), lossy, days_remaining)
    return solve_day(price_hat, float(initial_energy), v, lossy)


def load_params(name):
    with np.load(os.path.join(MODEL_DIR, name)) as z:
        return {k: z[k] for k in z.files}


fallbacks = 0   # number of days safe_schedule had to go idle


def safe_schedule(params, lossy, *inputs):
    """schedule_day for submission: an error gives an idle (feasible) day, never silently.

    The traceback goes to stderr and `fallbacks` is incremented; DFL_STRICT=1 raises instead.
    """
    global fallbacks
    try:
        p = schedule_day(params, lossy, *inputs)
    except Exception:
        if os.environ.get("DFL_STRICT") == "1":
            raise
        fallbacks += 1
        traceback.print_exc()
        print("scheduler error: using an idle schedule", file=sys.stderr)
        p = np.zeros(T)
    return p.reshape(T, 1)


def rollout(scheduler, data, days, lossy):
    """Evaluator-style run: start full, carry energy over. Returns each day's revenue."""
    e_in, e_out = etas(lossy)
    s, rev = S_MAX, []
    for k, i in enumerate(days):
        p = scheduler(int(data["month"][i]), int(data["day"][i]), int(data["weekday"][i]),
                      s, len(days) - 1 - k, data["net_load_forecast"][i].reshape(T, 1),
                      data["past_net_load_forecasts"][i], data["past_realized_net_load"][i],
                      data["past_realized_da_prices"][i]).ravel()
        if not is_feasible(p, s, e_in, e_out):
            raise RuntimeError(f"infeasible schedule on day index {i}")
        rev.append(float(-data["price"][i] @ p))
        s = storage_path(p, s, e_in, e_out)[-1]
    return np.array(rev)
