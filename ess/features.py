"""Features built from the raw scheduler inputs (layout in data.py).

Everything is expressed relative to the trailing 7-day window the evaluator hands us:
prices are centred and scaled by the window's price level and spread, net load by the
window's forecast level and spread. Targets are scaled the same way, so a model learns
"how does today's price shape differ from last week's", which carries over to a test
period whose price level differs from the training year.
"""
import numpy as np
from .data import SL_CAL, SL_FC, SL_PAST_FC, SL_PAST_NL, SL_PAST_PR

MIN_PRICE_SCALE = 1.0   # $/MWh floor on the price scale (the training year's minimum is 6.9)


def split_raw(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n = len(X)
    return dict(cal=X[:, SL_CAL], fc=X[:, SL_FC],
                pfc=X[:, SL_PAST_FC].reshape(n, 7, 24),
                pnl=X[:, SL_PAST_NL].reshape(n, 7, 24),
                ppr=X[:, SL_PAST_PR].reshape(n, 7, 24))


def scales(X):
    """Per-day price centre (median of the past week's 168 prices) and scale (their mean
    absolute deviation, far less sensitive to price spikes than the standard deviation)."""
    flat = split_raw(X)["ppr"].reshape(len(np.atleast_2d(X)), -1)
    center = np.median(flat, axis=1)
    return center, np.maximum(np.mean(np.abs(flat - center[:, None]), axis=1), MIN_PRICE_SCALE)


def _net_load_scale(r):
    """Per-day centre and spread of the past week's net-load forecasts."""
    flat = r["pfc"].reshape(len(r["fc"]), -1)
    return flat.mean(1), np.maximum(flat.std(1), 500.0)


def local_features(X):
    """Features of each target hour for the linear model: n x 24 x 15.

    Per hour: that hour's price on each of the past 7 days (7), five net-load terms (today's
    forecast, its gap to the weekly mean and to yesterday's forecast, its slope, yesterday's
    forecast error) and three day-level summaries.
    """
    r = split_raw(X)
    pc, ps = scales(X)
    nc, ns = _net_load_scale(r)
    ppr = (r["ppr"] - pc[:, None, None]) / ps[:, None, None]        # n x 7 x 24
    pfc = (r["pfc"] - nc[:, None, None]) / ns[:, None, None]
    fc = (r["fc"] - nc[:, None]) / ns[:, None]                      # n x 24
    ynl = (r["pnl"][:, 0] - nc[:, None]) / ns[:, None]
    fm = pfc.mean(1)
    day = np.column_stack([fc.mean(1) - fm.mean(1), ppr[:, 0].mean(1), fc.max(1) - fc.min(1)])
    lag = np.transpose(ppr, (0, 2, 1))                              # n x 24 x 7
    nl = np.stack([fc, fc - fm, fc - pfc[:, 0], np.roll(fc, -1, 1) - np.roll(fc, 1, 1),
                   ynl - pfc[:, 0]], axis=2)                        # n x 24 x 5
    return np.concatenate([lag, nl, np.repeat(day[:, None, :], 24, axis=1)], axis=2)


def hour_features(X):
    """One row per (day, hour) for the random forest: (n*24) x 21."""
    r = split_raw(X)
    n = len(r["fc"])
    pc, ps = [a[:, None] for a in scales(X)]
    nc, ns = [a[:, None] for a in _net_load_scale(r)]
    fc, yfc, ynl = (r["fc"] - nc) / ns, (r["pfc"][:, 0] - nc) / ns, (r["pnl"][:, 0] - nc) / ns
    ypr, p2, p7 = [(r["ppr"][:, k] - pc) / ps for k in (0, 1, 6)]
    pm, fm = (r["ppr"].mean(1) - pc) / ps, (r["pfc"].mean(1) - nc) / ns
    wd = r["cal"][:, 2]
    rows = []
    for h in range(24):
        hm, hp = (h - 1) % 24, (h + 1) % 24
        rows.append(np.column_stack([
            np.full(n, h), np.zeros(n), (wd - 1) % 7,          # hour, horizon (0 = today), weekday
            fc[:, h], fc[:, hm], fc[:, hp], fc[:, h] - yfc[:, h], fc[:, h] - fm[:, h],
            ynl[:, h] - yfc[:, h],
            ypr[:, h], p2[:, h], p7[:, h], pm[:, h],
            fc.mean(1), fc.min(1), fc.max(1), (fc - yfc).mean(1),
            ypr.mean(1), ypr.min(1), ypr.max(1), ps[:, 0],
        ]))
    return np.stack(rows, axis=1).reshape(n * 24, -1)
