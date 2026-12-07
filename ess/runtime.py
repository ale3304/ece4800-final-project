# Shared by schedule_lossless.py and schedule_lossy.py:
# inputs -> price forecast (average of two methods) -> LP -> feasibility repair.
# A model that fails to load is left out; if the scheduler fails the zero schedule is returned.
import os
import sys
import warnings
import numpy as np

from . import battery as B
from . import mlp, forest
from .data import ART_DIR, pack_raw, SL_PAST_PR
from .optimize import solve_schedule

_STATE = {}


def _warn(msg):
    print(f"[ess] WARNING: {msg}", file=sys.stderr)


def _try(what, fn, default):
    try:
        return fn()
    except Exception as ex:
        _warn(f"{what} unavailable ({type(ex).__name__}: {ex})")
        return default


def _mlps():
    z = np.load(os.path.join(ART_DIR, "mlp.npz"))
    return [{a: z[f"{a}{k}"] for a in mlp.WEIGHTS} for k in range(int(z["n"]))]


def _forest():
    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(os.path.join(ART_DIR, "forest.joblib"))


# each piece loads on its own, so a missing file costs that piece and not the whole schedule
def _load():
    if not _STATE:
        _STATE["mlp"] = _try("neural nets", _mlps, [])
        _STATE["forest"] = _try("random forest", _forest, None)
    return _STATE


def _net_forecast(nets, x):
    return np.mean([mlp.predict(c, x)[0] for c in nets], axis=0)


def _forest_forecast(m, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return forest.predict(m, x)[0]


# 24 prices in $/MWh: average of the methods that give finite prices (net pair, forest), else the 7-day mean
def forecast(x):
    st = _load()
    methods = []
    if st["mlp"]:
        methods.append(_try("neural net forecast", lambda: _net_forecast(st["mlp"], x), None))
    if st["forest"] is not None:
        methods.append(_try("random forest forecast", lambda: _forest_forecast(st["forest"], x), None))
    methods = [m for m in methods if m is not None and np.all(np.isfinite(m))]
    if not methods:
        methods.append(x[SL_PAST_PR].reshape(7, 24).mean(0))
    return np.mean(methods, axis=0)


def schedule(lossy, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    s0 = float(np.clip(float(np.asarray(initial_energy).ravel()[0]), 0.0, B.S_MAX))
    try:
        x = pack_raw(month, day, weekday, net_load_forecast, past_net_load_forecasts,
                     past_realized_net_load, past_realized_da_prices)
        p = solve_schedule(forecast(x), s0, lossy)
    except Exception as ex:
        _warn(f"scheduler failed ({type(ex).__name__}: {ex}); returning the zero schedule")
        p = np.zeros(B.T)
    p = B.repair(np.asarray(p, dtype=float).ravel()[:B.T], s0, lossy)
    if p.shape != (B.T,) or not B.is_feasible(p, s0, lossy, tol=0.0):
        p = np.zeros(B.T)
    return p.reshape(B.T, 1)
