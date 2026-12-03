# Shared by schedule_lossless.py and schedule_lossy.py:
# inputs -> price forecast (two SPO+ linear models + forest) -> LP -> feasibility repair.
# Every stage falls back to something simpler; the last resort is the zero schedule.
import os
import sys
import warnings
import numpy as np

from . import battery as B
from . import linear, forest
from .data import ROOT, pack_raw, load_config, SL_PAST_PR
from .features import scales

ART = os.path.join(ROOT, "artifacts")
_STATE = {}


def _warn(msg):
    print(f"[ess] WARNING: {msg}", file=sys.stderr)


def _load():
    if _STATE:
        return _STATE
    _STATE["cfg"] = load_config()
    z = np.load(os.path.join(ART, "correctors.npz"))
    _STATE["corr"] = [dict(W=z[f"W{k}"], b=z[f"b{k}"], mu=z[f"mu{k}"], sd=z[f"sd{k}"])
                      for k in range(int(z["n"]))]
    _STATE["delta_unit"] = z["delta_unit"]
    try:
        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _STATE["forest"] = joblib.load(os.path.join(ART, "forest.joblib"))
    except Exception as ex:                      # scikit-learn missing or incompatible version
        _warn(f"random forest unavailable ({type(ex).__name__}: {ex}); using linear models only")
        _STATE["forest"] = None
    return _STATE


# 24 prices in $/MWh; falls back to the linear models, then the 7-day mean
def forecast(x):
    st = _load()
    parts = []
    try:
        parts += [linear.predict(c, x)[0] for c in st["corr"]]
    except Exception as ex:
        _warn(f"linear model failed ({ex})")
    if st["forest"] is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parts.append(forest.predict(st["forest"], x)[0])
        except Exception as ex:
            _warn(f"random forest failed ({ex})")
    if not parts:
        parts = [x[SL_PAST_PR].reshape(7, 24).mean(0)]
    return np.mean(parts, axis=0)


def _optimize(lam, s0, lossy, delta):
    try:
        from .optimize import solve_schedule
        return solve_schedule(lam, s0, lossy=lossy, delta=delta)
    except Exception as ex:
        _warn(f"CVXPY path failed ({type(ex).__name__}: {ex}); using SciPy")
    from .fallback_lp import solve
    return solve(lam, s0, lossy=lossy, delta=delta)


def schedule(lossy, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    s0 = float(np.clip(float(np.asarray(initial_energy).ravel()[0]), 0.0, B.S_MAX))
    try:
        st = _load()
        x = pack_raw(month, day, weekday, net_load_forecast, past_net_load_forecasts,
                     past_realized_net_load, past_realized_da_prices)
        lam = forecast(x)
        kappa = float(st["cfg"]["kappa_lossy" if lossy else "kappa_lossless"])
        delta = kappa * scales(x)[1][0] * st["delta_unit"] if kappa > 0 else None
        p = _optimize(lam, s0, lossy, delta)
    except Exception as ex:
        _warn(f"scheduler failed ({type(ex).__name__}: {ex}); returning the zero schedule")
        p = np.zeros(B.T)
    p = B.repair(np.asarray(p, dtype=float).ravel()[:B.T], s0, lossy)
    if p.shape != (B.T,) or not B.is_feasible(p, s0, lossy, tol=0.0):
        p = np.zeros(B.T)
    return p.reshape(B.T, 1)
