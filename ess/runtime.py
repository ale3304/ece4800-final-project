# Shared by schedule_lossless.py and schedule_lossy.py:
# inputs -> price forecast (average of three methods) -> LP -> feasibility repair.
# Every stage falls back to something simpler; the last resort is the zero schedule.
import os
import sys
import warnings
import numpy as np

from . import battery as B
from . import linear, mlp, forest
from .data import ROOT, pack_raw, load_config, SL_PAST_PR
from .features import scales

ART = os.path.join(ROOT, "artifacts")
_STATE = {}


def _warn(msg):
    print(f"[ess] WARNING: {msg}", file=sys.stderr)


def _try(what, fn, default):
    try:
        return fn()
    except Exception as ex:
        _warn(f"{what} unavailable ({type(ex).__name__}: {ex})")
        return default


def _correctors():
    z = np.load(os.path.join(ART, "correctors.npz"))
    return [dict(W=z[f"W{k}"], b=z[f"b{k}"], mu=z[f"mu{k}"], sd=z[f"sd{k}"])
            for k in range(int(z["n"]))], z["delta_unit"]


def _mlps():
    z = np.load(os.path.join(ART, "mlp.npz"))
    return [{a: z[f"{a}{k}"] for a in ("W1", "b1", "w2", "b2", "b", "mu", "sd")} for k in range(int(z["n"]))]


def _forest():
    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(os.path.join(ART, "forest.joblib"))


# each piece loads on its own, so a missing file costs that piece and not the whole schedule
def _load():
    if not _STATE:
        _STATE["cfg"] = _try("config.json", load_config, {})
        _STATE["corr"], _STATE["delta_unit"] = _try("linear models", _correctors, ([], None))
        _STATE["mlp"] = _try("neural nets", _mlps, [])
        _STATE["forest"] = _try("random forest", _forest, None)
    return _STATE


# 24 prices in $/MWh: average of the methods that loaded (linear pair, net pair, forest), else the 7-day mean
def forecast(x):
    st = _load()
    methods = []
    for what, models, predict in (("linear model", st["corr"], linear.predict), ("neural net", st["mlp"], mlp.predict)):
        try:
            if models:
                methods.append(np.mean([predict(c, x)[0] for c in models], axis=0))
        except Exception as ex:
            _warn(f"{what} failed ({ex})")
    if st["forest"] is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                methods.append(forest.predict(st["forest"], x)[0])
        except Exception as ex:
            _warn(f"random forest failed ({ex})")
    if not methods:
        methods.append(x[SL_PAST_PR].reshape(7, 24).mean(0))
    return np.mean(methods, axis=0)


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
        kappa = float(st["cfg"].get("kappa_lossy" if lossy else "kappa_lossless", 0.0))
        robust = kappa > 0 and st["delta_unit"] is not None
        delta = kappa * scales(x)[1][0] * st["delta_unit"] if robust else None
        p = _optimize(lam, s0, lossy, delta)
    except Exception as ex:
        _warn(f"scheduler failed ({type(ex).__name__}: {ex}); returning the zero schedule")
        p = np.zeros(B.T)
    p = B.repair(np.asarray(p, dtype=float).ravel()[:B.T], s0, lossy)
    if p.shape != (B.T,) or not B.is_feasible(p, s0, lossy, tol=0.0):
        p = np.zeros(B.T)
    return p.reshape(B.T, 1)
