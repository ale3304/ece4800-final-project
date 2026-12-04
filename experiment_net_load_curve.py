"""Test a piecewise-linear net-load correction to the seven-day price forecast."""

from itertools import product

import numpy as np
from scipy.optimize import nnls

from ess.data import build_dataset, load_config
from ess.features import scales, split_raw
from validate import FIRST_VAL_ROW, month_folds, simulate, walk_forward


SEGMENTS = (1, 2, 3)
STRENGTHS = (0.5, 1.0)
FIRST_CHECK_MONTH = 8
BLEND_SHARES = (0.1, 0.25, 0.5)


def segment_increments(load, reference, knots):
    """Return the difference in length traversed along each segment, in GW."""
    load = load / 1000.0
    reference = reference / 1000.0
    edges = np.r_[-np.inf, knots, np.inf]
    return (np.clip(load[..., None], edges[:-1], edges[1:])
            - np.clip(reference[..., None], edges[:-1], edges[1:]))


def load_correction(load, reference, prices, baseline, price_scale, train, val, segments):
    quantiles = np.arange(1, segments) / segments
    knots = np.unique(np.quantile(load[train] / 1000.0, quantiles))
    x = segment_increments(load[train], reference[train], knots)
    design = (x / price_scale[train, None, None]).reshape(-1, x.shape[-1])
    target = ((prices[train] - baseline[train]) / price_scale[train, None]).ravel()
    slopes, _ = nnls(design, target)
    return segment_increments(load[val], reference[val], knots) @ slopes


def causal_radius(prices, blend, scale, folds):
    errors = np.abs(prices - blend) / scale[:, None]
    radius = np.ones_like(prices)
    for _, val in folds[1:]:
        radius[val] = errors[FIRST_VAL_ROW:val[0]].mean(axis=0)
    return radius


def evaluate_candidate(candidate, setting, prior, blend, prices, margins, months, high_shift):
    cutoff = months >= FIRST_CHECK_MONTH
    fit = ~cutoff
    print(f"\nSelected curve: {setting[0]} segments, strength {setting[1]:.1f}")
    for label, lossy, margin in zip(("lossless", "lossy"), (False, True), margins):
        forecasts = (("seven-day mean", prior), ("main forecast", blend), ("net-load correction", candidate))
        daily = {name: simulate(forecast, prices, lossy, margin) for name, forecast in forecasts}
        print(f"\n{label}")
        for name, _ in forecasts:
            print(f"  {name:20}  Apr–Jul ${daily[name][fit].sum():,.2f}  "
                  f"Aug–Dec ${daily[name][cutoff].sum():,.2f}")
        versus_prior = daily["net-load correction"] - daily["seven-day mean"]
        versus_main = daily["net-load correction"] - daily["main forecast"]
        for month in np.unique(months[cutoff]):
            mask = months == month
            print(f"  month {month:2}  vs seven-day {versus_prior[mask].sum():+8.2f}  "
                  f"vs main {versus_main[mask].sum():+8.2f}")
        large_shift = cutoff & high_shift
        print(f"  Aug–Dec totals  vs seven-day {versus_prior[cutoff].sum():+.2f}  "
              f"vs main {versus_main[cutoff].sum():+.2f}")
        print(f"  High load-shape shift ({large_shift.sum()} days)  "
              f"vs seven-day {versus_prior[large_shift].sum():+.2f}  "
              f"vs main {versus_main[large_shift].sum():+.2f}")
        print(f"  Other Aug–Dec days ({(cutoff & ~high_shift).sum()} days)  "
              f"vs seven-day {versus_prior[cutoff & ~high_shift].sum():+.2f}  "
              f"vs main {versus_main[cutoff & ~high_shift].sum():+.2f}")


def evaluate_blend(candidate, main_forecast, prices, margins, months):
    """Add a small share of the corrected forecast and tune only on April–July."""
    fit = months < FIRST_CHECK_MONTH
    batteries = (False, True)
    tune_margins = tuple(None if margin is None else margin[fit] for margin in margins)
    main_tune = [simulate(main_forecast[fit], prices[fit], lossy, margin).sum()
                 for lossy, margin in zip(batteries, tune_margins)]
    difference = candidate - main_forecast
    gains = {}
    print("\nBlend with main, April–July gains")
    for share in BLEND_SHARES:
        forecast = main_forecast[fit] + share * difference[fit]
        gain = [simulate(forecast, prices[fit], lossy, margin).sum() - baseline
                for lossy, margin, baseline in zip(batteries, tune_margins, main_tune)]
        gains[share] = sum(gain)
        print(f"  share {share:.2f}  lossless {gain[0]:+8.2f}  lossy {gain[1]:+8.2f}")
    share = max(gains, key=gains.get)
    if gains[share] <= 0.:
        print("Tuning favors main. Reporting the best blend for comparison.")

    forecast = main_forecast + share * difference
    print(f"Selected share {share:.2f}, August–December")
    for label, lossy, margin in zip(("lossless", "lossy"), batteries, margins):
        baseline = simulate(main_forecast, prices, lossy, margin)
        revenue = simulate(forecast, prices, lossy, margin)
        improvement = revenue - baseline
        monthly = [improvement[months == month].sum()
                   for month in np.unique(months[~fit])]
        monthly_text = ", ".join(f"{change:+.2f}" for change in monthly)
        print(f"  {label:8}  revenue ${revenue[~fit].sum():,.2f}  "
              f"change ${improvement[~fit].sum():+,.2f}  "
              f"monthly changes {monthly_text}")


def main():
    raw, prices = build_dataset()
    split = split_raw(raw)
    load = split["fc"]
    reference = split["pfc"].mean(axis=1)
    baseline = split["ppr"].mean(axis=1)
    price_scale = scales(raw)[1]
    months = raw[:, 0].astype(int)
    folds = month_folds(months)
    tune_end = next(val[0] for _, val in folds if months[val[0]] == FIRST_CHECK_MONTH)
    start = FIRST_VAL_ROW
    blend = np.mean(list(walk_forward(raw, prices).values()), axis=0)
    radius = causal_radius(prices, blend, price_scale, folds)
    config = load_config()
    tune = slice(start, tune_end)
    tune_folds = [(train, val) for train, val in folds if val[0] < tune_end]
    check_folds = [(train, val) for train, val in folds if val[0] >= tune_end]
    kappas = (config["kappa_lossless"], config["kappa_lossy"])
    margins = tuple(kappa * price_scale[:, None] * radius if kappa else None for kappa in kappas)
    tune_margins = tuple(None if margin is None else margin[tune] for margin in margins)
    tune_refs = [simulate(baseline[tune], prices[tune], lossy, margin).sum()
                 for lossy, margin in zip((False, True), tune_margins)]

    corrections = {}
    for segments in SEGMENTS:
        predicted = np.full_like(prices, np.nan)
        for train, val in tune_folds:
            predicted[val] = load_correction(load, reference, prices, baseline, price_scale,
                                             train, val, segments)
        corrections[segments] = predicted

    results = {}
    print("April–July tuning, dollars above the seven-day mean")
    for segments, strength in product(SEGMENTS, STRENGTHS):
        forecast = baseline[tune] + strength * corrections[segments][tune]
        gains = [simulate(forecast, prices[tune], lossy, margin).sum() - base
                 for lossy, margin, base in zip((False, True), tune_margins, tune_refs)]
        results[segments, strength] = sum(gains)
        print(f"  {segments} segments  strength {strength:.1f}  "
              f"lossless {gains[0]:+8.2f}  lossy {gains[1]:+8.2f}")
    setting = max(results, key=results.get)
    if results[setting] <= 0.0:
        print("Tuning favors zero correction. Later corrected results are diagnostic.")
    segments, strength = setting
    correction = corrections[segments]
    for train, val in check_folds:
        correction[val] = load_correction(load, reference, prices, baseline, price_scale,
                                         train, val, segments)

    load_change = load - reference
    shape_change = load_change.std(axis=1)
    cutoff = np.quantile(shape_change[tune], 0.75)
    high_shift = shape_change >= cutoff
    print(f"High load-shape shift cutoff  {cutoff:,.0f} MW "
          "standard deviation of hourly load change")
    check_margins = tuple(None if margin is None else margin[start:] for margin in margins)
    candidate = baseline[start:] + strength * correction[start:]
    evaluate_candidate(candidate, setting, baseline[start:], blend[start:], prices[start:],
                       check_margins, months[start:], high_shift[start:])
    evaluate_blend(candidate, blend[start:], prices[start:], check_margins, months[start:])


if __name__ == "__main__":
    main()
