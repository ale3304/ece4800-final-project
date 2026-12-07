# Shared by schedule_lossless.py and schedule_lossy.py:
# inputs -> price forecast (weighted net pair + forest) -> LP -> feasibility repair.
# A model that fails to load is left out; if the scheduler fails the zero schedule is returned.
# With refit_days > 0 in config.json the models are refitted during a run (ess/online.py).
import os
import sys
import warnings
import numpy as np

from . import battery as B
from . import mlp, forest
from .data import ART_DIR, pack_raw, load_config, SL_PAST_PR
from .online import OnlineRefit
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
        _STATE["cfg"] = _try("config.json", load_config, {})
        _STATE["mlp"] = _try("neural nets", _mlps, [])
        _STATE["forest"] = _try("random forest", _forest, None)
    return _STATE


def _net_forecast(nets, x):
    return np.mean([mlp.predict(c, x)[0] for c in nets], axis=0)


def _forest_forecast(m, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return forest.predict(m, x)[0]


# 24 prices in $/MWh: the methods that give finite prices (net pair, forest) weighted by "blend"
# in config.json, else the 7-day mean; st holds the fitted artifacts or the models refitted in the run
def forecast(x, st=None):
    st = _load() if st is None else st
    w = _load()["cfg"].get("blend", {})
    nets = [c for c in st["mlp"] if c is not None]
    methods = []
    if nets:
        methods.append((_try("neural net forecast", lambda: _net_forecast(nets, x), None), float(w.get("mlp", 1.0))))
    if st["forest"] is not None:
        methods.append((_try("random forest forecast", lambda: _forest_forecast(st["forest"], x), None),
                        float(w.get("forest", 1.0))))
    methods = [(m, wt) for m, wt in methods if m is not None and np.all(np.isfinite(m))]
    if not methods:
        return x[SL_PAST_PR].reshape(7, 24).mean(0)
    weights = [wt for _, wt in methods]
    return np.average([m for m, _ in methods], axis=0, weights=weights if sum(weights) > 0 else None)


# the models to forecast with today: the fitted artifacts, or with refit_days > 0 in config.json
# one OnlineRefit per battery, kept between calls; any error leaves the fitted artifacts in use
def _models(lossy, st, month, day, days_remaining, x):
    every = int(st["cfg"].get("refit_days", 0))
    key = ("online", bool(lossy))
    if every <= 0 or st.get(key, True) is None:
        return st
    try:
        if key not in st:
            st[key] = OnlineRefit(st, st["cfg"], every, int(st["cfg"].get("refit_window", 365)), _warn)
        return st[key].day((int(month), int(day), int(days_remaining)), x)
    except Exception as ex:
        _warn(f"online refitting failed ({type(ex).__name__}: {ex}); using the fitted models")
        st[key] = None
        return st


# missing (NaN or infinite) inputs -> the same hour's mean over the matrix's other days
# (and over extra, if given); an hour missing on every day takes the overall mean
def _fill(m, extra=None):
    m = np.array(m, dtype=float).reshape(B.T, -1)
    m[~np.isfinite(m)] = np.nan
    if not np.isnan(m).any():
        return m
    ref = m if extra is None else np.hstack([m, extra])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # all-NaN slices
        hour = np.nanmean(ref, axis=1)
        hour = np.where(np.isnan(hour), np.nanmean(ref), hour)
    _warn(f"{int(np.isnan(m).sum())} missing input value(s) filled")
    return np.where(np.isnan(m), hour[:, None], m)


def schedule(lossy, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    s0 = float(np.clip(float(np.asarray(initial_energy).ravel()[0]), 0.0, B.S_MAX))
    try:
        st = _load()
        past_fc = _fill(past_net_load_forecasts)
        x = pack_raw(month, day, weekday, _fill(net_load_forecast, past_fc), past_fc,
                     _fill(past_realized_net_load), _fill(past_realized_da_prices))
        lam = forecast(x, _models(lossy, st, month, day, days_remaining, x))
        p = solve_schedule(lam, s0, lossy)
    except Exception as ex:
        _warn(f"scheduler failed ({type(ex).__name__}: {ex}); returning the zero schedule")
        p = np.zeros(B.T)
    p = B.repair(np.asarray(p, dtype=float).ravel()[:B.T], s0, lossy)
    if p.shape != (B.T,) or not B.is_feasible(p, s0, lossy, tol=0.0):
        p = np.zeros(B.T)
    return p.reshape(B.T, 1)
