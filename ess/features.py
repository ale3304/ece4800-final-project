# Features from the raw inputs, scaled by the level and spread of the trailing 7-day window.
import numpy as np

from .data import SL_CAL, SL_FC, SL_PAST_FC, SL_PAST_NL, SL_PAST_PR

MIN_PRICE_SCALE = 1.0   # $/MWh
MIN_LOAD_SCALE = 500.0  # MW


def split_raw(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n = len(X)
    return dict(cal=X[:, SL_CAL], fc=X[:, SL_FC],
                pfc=X[:, SL_PAST_FC].reshape(n, 7, 24),
                pnl=X[:, SL_PAST_NL].reshape(n, 7, 24),
                ppr=X[:, SL_PAST_PR].reshape(n, 7, 24))


# per-day price centre (median of the past week) and scale (mean absolute deviation)
def scales(X):
    flat = split_raw(X)["ppr"].reshape(len(np.atleast_2d(X)), -1)
    center = np.median(flat, axis=1)
    return center, np.maximum(np.mean(np.abs(flat - center[:, None]), axis=1), MIN_PRICE_SCALE)


# per-day mean and spread of the past week's net-load forecasts
def _net_load_scale(r):
    flat = r["pfc"].reshape(len(r["fc"]), -1)
    return flat.mean(1), np.maximum(flat.std(1), MIN_LOAD_SCALE)


# net: n x 24 x 15 (7 lagged prices, 5 net-load terms, 3 day summaries)
def local_features(X):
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


# forest: one row per (day, hour), (n*24) x 21
def hour_features(X):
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
            np.full(n, h), np.zeros(n), (wd - 1) % 7,          # hour, unused zero column, weekday
            fc[:, h], fc[:, hm], fc[:, hp], fc[:, h] - yfc[:, h], fc[:, h] - fm[:, h],
            ynl[:, h] - yfc[:, h],
            ypr[:, h], p2[:, h], p7[:, h], pm[:, h],
            fc.mean(1), fc.min(1), fc.max(1), (fc - yfc).mean(1),
            ypr.mean(1), ypr.min(1), ypr.max(1), ps[:, 0],
        ]))
    return np.stack(rows, axis=1).reshape(n * 24, -1)
