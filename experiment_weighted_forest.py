"""Weight forest training hours by how much their prices affect main's dispatch."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ess import battery
from ess.data import build_dataset, load_config
from ess.features import hour_features, scales
from ess.optimize import solve_schedule
from validate import FIRST_VAL_ROW, month_folds, simulate, walk_forward


FIRST_CHECK_MONTH = 8
PERTURBATION = 0.5
MIN_MOVEMENT = 0.05
MAX_RELATIVE_WEIGHT = 4.0
STRENGTHS = (0.25, 0.5, 0.75)


def hourly_sensitivity(forecast, schedule, initial_energy, lossy, margin, magnitude):
    movement = np.zeros(battery.T)
    if magnitude == 0.:
        return movement
    modified = forecast.copy()
    for hour in range(battery.T):
        for sign in (-1, 1):
            modified[hour] = forecast[hour] + sign * magnitude
            alternative = solve_schedule(modified, initial_energy, lossy, margin)
            change = abs(alternative[hour] - schedule[hour])
            if change >= MIN_MOVEMENT:
                movement[hour] += change / 2
        modified[hour] = forecast[hour]
    return movement


def normalize(movement):
    """Give each day equal average weight, with a cap before final normalization."""
    mean = movement.mean()
    if mean == 0.:
        return np.ones(battery.T)
    importance = np.minimum(movement / mean, MAX_RELATIVE_WEIGHT)
    return importance / importance.mean()


def sensitivity_weights(blend, scale, margins, last_train_row):
    weights = np.ones_like(blend)
    energy = [battery.S_MAX, battery.S_MAX]
    for day in range(FIRST_VAL_ROW, last_train_row):
        per_battery = []
        for index, lossy in enumerate((False, True)):
            margin = None if margins[index] is None else margins[index][day]
            base = solve_schedule(blend[day], energy[index], lossy, margin)
            movement = hourly_sensitivity(blend[day], base, energy[index], lossy, margin,
                                          PERTURBATION * scale[day])
            per_battery.append(normalize(movement))
            energy[index] = battery.trajectory(base, energy[index], lossy)[-1]
        weights[day] = np.mean(per_battery, axis=0)
    return weights


def predict_forest(features, targets, center, scale, weights, folds, options, seed):
    forecast = []
    for train, val in folds:
        model = RandomForestRegressor(n_jobs=4, random_state=seed, **options)
        x = features[train].reshape(-1, features.shape[-1])
        w = weights[train].ravel()
        # Match main's original fit for folds with no nonuniform training weights.
        model.fit(x, targets[train].ravel(), sample_weight=None if np.all(w == 1.) else w)
        current = features[val].reshape(-1, features.shape[-1])
        prediction = model.predict(current).reshape(len(val), battery.T)
        forecast.append(prediction * scale[val, None] + center[val, None])
    return np.vstack(forecast)


def main():
    raw, prices = build_dataset()
    config = load_config()
    center, scale = scales(raw)
    features = hour_features(raw).reshape(*prices.shape, -1)
    targets = (prices - center[:, None]) / scale[:, None]
    months = raw[:, 0].astype(int)
    folds = month_folds(months)
    tune_folds = [(train, val) for train, val in folds if months[val[0]] < FIRST_CHECK_MONTH]
    check_folds = [(train, val) for train, val in folds if months[val[0]] >= FIRST_CHECK_MONTH]
    start, cutoff = FIRST_VAL_ROW, check_folds[0][1][0]
    tune_size = cutoff - start
    oof = walk_forward(raw, prices)
    spo = oof["spo_lossless"] + oof["spo_lossy"]
    blend = (spo + oof["forest"]) / 3.0
    errors = np.abs(prices - blend) / scale[:, None]
    radius = np.ones_like(prices)
    for _, val in folds[1:]:
        radius[val] = errors[start:val[0]].mean(axis=0)
    kappas = (config["kappa_lossless"], config["kappa_lossy"])
    margins = [k * scale[:, None] * radius if k else None for k in kappas]

    def replay(prediction, rows):
        forecast = (spo[rows] + prediction) / 3.0
        return np.array([simulate(forecast, prices[rows], lossy,
                                  None if margin is None else margin[rows])
                         for lossy, margin in zip((False, True), margins)])

    tune_rows = slice(start, cutoff)
    all_rows = slice(start, None)
    reference = replay(oof["forest"][all_rows], all_rows)
    print("Measuring the dispatch response to plus and minus price perturbations.", flush=True)
    last_train_row = max(train[-1] for train, _ in folds) + 1
    sensitivity = sensitivity_weights(blend, scale, margins, last_train_row)
    assert np.allclose(sensitivity.mean(axis=1), 1.)
    print(f"Nonuniform weights on {np.any(sensitivity != 1, axis=1).sum()} training days.",
          flush=True)

    seed = config["seed"]
    options = config["forest"]
    tuning = {}
    for strength in STRENGTHS:
        weights = (1 - strength) + strength * sensitivity
        forecast = predict_forest(features, targets, center, scale, weights, tune_folds, options, seed)
        gains = replay(forecast, tune_rows) - reference[:, :tune_size]
        tuning[strength] = gains.sum(axis=1), forecast
        print(f"April–July weight strength {strength:.2f}  "
              f"change {gains.sum(axis=1).round(2)}", flush=True)

    chosen = max(tuning, key=lambda strength: tuning[strength][0].sum())
    print(f"Selected strength {chosen:.2f}", flush=True)
    if tuning[chosen][0].sum() <= 0.:
        print("Tuning favors main. Reporting the best weighted variant for comparison.", flush=True)
    weights = (1 - chosen) + chosen * sensitivity
    for test_seed in (seed, seed + 1, seed + 2):
        early = (tuning[chosen][1] if test_seed == seed else
                 predict_forest(features, targets, center, scale, weights, tune_folds, options, test_seed))
        late = predict_forest(features, targets, center, scale, weights, check_folds, options, test_seed)
        prediction = np.vstack([early, late])
        revenue = replay(prediction, all_rows)
        if test_seed == seed:
            comparison = reference
        else:
            unweighted = predict_forest(features, targets, center, scale, np.ones_like(sensitivity),
                                         folds, options, test_seed)
            comparison = replay(unweighted, all_rows)
        change = revenue - comparison
        print(f"Seed {test_seed}  April–July change {change[:, :tune_size].sum(axis=1).round(2)}  "
              f"August–December change {change[:, tune_size:].sum(axis=1).round(2)}", flush=True)
        if test_seed == seed:
            for month in np.unique(months[cutoff:]):
                mask = months[start:] == month
                print(f"  month {month:2}  change {change[:, mask].sum(axis=1).round(2)}", flush=True)


if __name__ == "__main__":
    main()
