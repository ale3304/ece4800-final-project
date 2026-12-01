"""Approach 2 scheduler (decision-focused predict-then-optimize), lossless battery."""

from dfl_core import load_params, safe_schedule

PARAMS = load_params("dfl_lossless.npz")   # at import, so a missing model fails visibly


def schedule_lossless(month, day, weekday, initial_energy, days_remaining,
                 net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                 past_realized_da_prices):
    return safe_schedule(PARAMS, False, month, day, weekday, initial_energy, days_remaining,
                         net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                         past_realized_da_prices)
