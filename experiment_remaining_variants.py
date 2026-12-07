"""Compare four forecast and scheduling changes against the deployed blend."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ess.data import build_dataset, load_config
from ess.features import hour_features, scales, split_raw
from validate import FIRST_VAL_ROW, month_folds, simulate, walk_forward


FIRST_CHECK_MONTH = 8


@dataclass
class Trial:
    name: str
    forecast: np.ndarray
    lossless_margin: np.ndarray | None


def residual_trials(features, prices, scale, folds, spo, main, margin, config):
    correction = np.zeros_like(prices)
    covered = np.zeros(len(prices), dtype=bool)
    for train, val in folds:
        eligible = train[train >= FIRST_VAL_ROW]
        if not eligible.size:
            continue
        target = (prices[eligible] - spo[eligible]) / scale[eligible, None]
        forest = RandomForestRegressor(n_jobs=4, random_state=config["seed"], **config["forest"])
        forest.fit(features[eligible].reshape(-1, features.shape[-1]), target.ravel())
        predicted = forest.predict(features[val].reshape(-1, features.shape[-1]))
        correction[val] = predicted.reshape(prices[val].shape) * scale[val, None]
        covered[val] = True
    for strength in (0.25, 0.5, 1.0):
        forecast = np.where(covered[:, None], spo + strength * correction, main)
        yield Trial(f"residual share {strength:.2f}", forecast, margin)


def tail_trials(features, prices, scale, folds, main, margin):
    n_hours = prices.shape[1]
    rank = prices.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
    cheapest = rank < 3
    most_expensive = rank >= n_hours - 3
    scores = np.zeros_like(prices)
    for train, val in folds:
        x = features[train].reshape(-1, features.shape[-1])
        current = features[val].reshape(-1, features.shape[-1])
        probabilities = []
        for target in (cheapest, most_expensive):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
            model.fit(x, target[train].ravel())
            probabilities.append(model.predict_proba(current)[:, 1].reshape(prices[val].shape))
        score = probabilities[1] - probabilities[0]
        score -= score.mean(axis=1, keepdims=True)
        scores[val] = np.clip(score, -1., 1.) * scale[val, None]
    for strength in (0.25, 0.5, 1.0):
        yield Trial(f"tail tilt {strength:.2f}", main + strength * scores, margin)


def margin_trials(main, scale, radius):
    flat = np.broadcast_to(radius.mean(axis=1, keepdims=True), radius.shape)
    yield Trial("no margin", main, None)
    for (label, shape), kappa in product((("flat", flat), ("hour-specific", radius)),
                                         (0.025, 0.05, 0.1, 0.2, 0.4)):
        yield Trial(f"{label}, kappa {kappa:g}", main, kappa * scale[:, None] * shape)


def gate_trials(raw, tune, spo, forest, main, margin):
    inputs = split_raw(raw)
    load_change = inputs["fc"] - inputs["pfc"].mean(axis=1)
    shape_shift = load_change.std(axis=1)
    threshold = np.quantile(shape_shift[tune], 0.75)
    calm = shape_shift < threshold
    print(f"Load-shape gate cutoff {threshold:,.0f} MW (April–July 75th percentile)", flush=True)
    for forest_share in (0.15, 0.25, 0.45):
        blended = (1.0 - forest_share) * spo + forest_share * forest
        yield Trial(f"forest share {forest_share:.2f} on low-shift days",
                    np.where(calm[:, None], blended, main), margin)


def run_trials(title, trials, prices, reference, months, tune, lossy_margin, batteries,
               flat_comparison=False):
    tune_size = tune.stop - tune.start
    all_rows = slice(tune.start, None)

    def replay(trial, rows):
        margins = {False: trial.lossless_margin, True: lossy_margin}
        return np.stack([simulate(trial.forecast[rows], prices[rows], lossy,
                                  None if margins[lossy] is None else margins[lossy][rows])
                         for lossy in batteries])

    results = []
    print(f"\n{title}  April–July differences in dollars", flush=True)
    for trial in trials:
        gain = replay(trial, tune).sum(axis=1) - reference[:, :tune_size].sum(axis=1)
        print(f"  {trial.name:43}  {gain.round(2)}", flush=True)
        results.append((gain.sum(), trial))

    best_gain, best = max(results, key=lambda result: result[0])
    if best_gain <= 0:
        print("  Tuning favors main. Best candidate shown for comparison.")
    change = replay(best, all_rows) - reference
    print(f"  Selected {best.name}", flush=True)
    print(f"  August–December change {change[:, tune_size:].sum(axis=1).round(2)}", flush=True)
    for month in np.unique(months[tune.stop:]):
        mask = months[all_rows] == month
        print(f"    month {month:2}  {change[:, mask].sum(axis=1).round(2)}", flush=True)
    if flat_comparison:
        flat_gain, flat = max((result for result in results if result[1].name.startswith("flat")),
                              key=lambda result: result[0])
        if flat is not best:
            change = replay(flat, all_rows) - reference
            print(f"  Best flat margin {flat.name}: April–July {flat_gain:+.2f}, "
                  f"August–December {change[:, tune_size:].sum():+.2f}", flush=True)


def main():
    raw, prices = build_dataset()
    config = load_config()
    months = raw[:, 0].astype(int)
    _, scale = scales(raw)
    features = hour_features(raw).reshape(*prices.shape, -1)
    folds = month_folds(months)
    start = FIRST_VAL_ROW
    cutoff = next(val[0] for _, val in folds if months[val[0]] == FIRST_CHECK_MONTH)
    tune = slice(start, cutoff)
    oof = walk_forward(raw, prices)
    spo = (oof["spo_lossless"] + oof["spo_lossy"]) / 2
    forest = oof["forest"]
    main_forecast = (oof["spo_lossless"] + oof["spo_lossy"] + forest) / 3
    errors = np.abs(prices - main_forecast) / scale[:, None]
    radius = np.ones_like(prices)
    for _, val in folds[1:]:
        radius[val] = errors[start:val[0]].mean(axis=0)
    margins = tuple(config[f"kappa_{name}"] * scale[:, None] * radius
                    if config[f"kappa_{name}"] else None for name in ("lossless", "lossy"))
    reference = np.array([simulate(main_forecast[start:], prices[start:], lossy,
                                   None if margin is None else margin[start:])
                          for lossy, margin in zip((False, True), margins)])
    residual = residual_trials(features, prices, scale, folds, spo, main_forecast, margins[0], config)
    tail = tail_trials(features, prices, scale, folds, main_forecast, margins[0])
    gate = gate_trials(raw, tune, spo, forest, main_forecast, margins[0])
    print("Two-column results are ordered lossless, lossy.", flush=True)
    run_trials("Forest on SPO+ errors", residual, prices, reference, months, tune, margins[1], (False, True))
    run_trials("Dispatch margins (lossless only)", margin_trials(main_forecast, scale, radius),
               prices, reference[:1], months, tune, margins[1], (False,), flat_comparison=True)
    run_trials("Top/bottom-hour classifiers", tail, prices, reference, months, tune, margins[1], (False, True))
    run_trials("Load-dependent forest weight", gate, prices, reference, months, tune, margins[1], (False, True))


if __name__ == "__main__":
    main()
