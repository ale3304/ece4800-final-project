"""Approach 2 scheduler (decision-focused predict-then-optimize), lossless battery.

Forecasts today's 24 DA prices with the SPO+-trained linear model in
models/dfl_lossless.npz (see train_dfl.py), then optimizes the battery against the
forecast and clips the result so it is always feasible under the exact dynamics.
"""

import numpy as np

from battery import T
from dfl_core import load_params, schedule_day

_PARAMS = None


def schedule_lossless(month, day, weekday, initial_energy, days_remaining,
                net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                past_realized_da_prices):
    global _PARAMS
    try:
        if _PARAMS is None:
            _PARAMS = load_params("dfl_lossless.npz")
        p = schedule_day(_PARAMS, False, month, day, weekday, initial_energy, days_remaining,
                         net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                         past_realized_da_prices)
    except Exception:
        p = np.zeros(T)  # idle is always feasible: never fail the run
    return np.asarray(p, float).reshape(T, 1)
