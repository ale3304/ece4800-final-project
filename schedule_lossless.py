"""Lossless battery scheduler (handout Section 3). See ess/runtime.py for the pipeline."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ess.runtime import schedule as _schedule  # noqa: E402


def schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                      past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    """Return the 24 x 1 charge(+)/discharge(-) schedule in MWh for the trading day."""
    return _schedule(False, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                     past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)
