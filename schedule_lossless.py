# Lossless battery scheduler; the pipeline is in ess/runtime.py.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ess.runtime import schedule as _schedule  # noqa: E402


# returns the 24 x 1 schedule in MWh (+ charge, - discharge)
def schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                      past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    return _schedule(False, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                     past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)
