"""Tune the tree model inside main's three-forecast blend by walk-forward revenue."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from ess.data import build_dataset, load_config
from ess.features import hour_features, scales
from validate import FIRST_VAL_ROW, month_folds, simulate, walk_forward


FIRST_CHECK_MONTH = 8
WORKERS = 4


@dataclass(frozen=True)
class Setting:
    family: str
    leaf: int
    features: float
    depth: int | None = None
    clip_target: bool = False

    def description(self):
        label = f"{self.family}, leaf {self.leaf}, features {self.features:.2f}"
        if self.depth is not None:
            label += f", depth {self.depth}"
        return label + (", winsorized" if self.clip_target else "")


SETTINGS = (
    *(Setting("RF", leaf, features) for leaf, features in product((2, 12, 24), (0.25, 0.75))),
    Setting("RF", 5, 0.5, depth=8),
    Setting("RF", 5, 0.5, clip_target=True),
    Setting("Extra Trees", 5, 0.5),
    Setting("Extra Trees", 12, 0.5),
    Setting("Day-bootstrap RF", 5, 0.5),
)


def fit_day_tree(x, y, seed, options):
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, x.shape[0], size=x.shape[0])
    model = DecisionTreeRegressor(random_state=seed, **options)
    return model.fit(x[sampled].reshape(-1, x.shape[-1]), y[sampled].ravel())


def forecast_fold(features, targets, center, scale, train, val, setting, seed, trees):
    x = features[train]
    y = targets[train]
    if setting.clip_target:
        y = np.clip(y, *np.quantile(y, (0.01, 0.99)))
    options = dict(min_samples_leaf=setting.leaf, max_features=setting.features,
                   max_depth=setting.depth)
    current = features[val].reshape(-1, features.shape[-1])
    if setting.family == "Day-bootstrap RF":
        seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=trees)
        models = Parallel(n_jobs=WORKERS, prefer="threads")(
            delayed(fit_day_tree)(x, y, int(s), options) for s in seeds
        )
        prediction = np.mean([model.predict(current) for model in models], axis=0)
    else:
        forest = RandomForestRegressor if setting.family == "RF" else ExtraTreesRegressor
        model = forest(n_estimators=trees, random_state=seed, n_jobs=WORKERS, **options)
        model.fit(x.reshape(-1, x.shape[-1]), y.ravel())
        prediction = model.predict(current)
    return prediction.reshape(len(val), -1) * scale[val, None] + center[val, None]


def forecast_rows(features, targets, center, scale, folds, setting, seed, trees):
    return np.vstack([forecast_fold(features, targets, center, scale, train, val, setting, seed, trees)
                      for train, val in folds])


def replay(forecast, prices, margins):
    return np.array([simulate(forecast, prices, lossy, margin)
                     for lossy, margin in zip((False, True), margins)])


def main():
    raw, prices = build_dataset()
    config = load_config()
    center, scale = scales(raw)
    features = hour_features(raw).reshape(*prices.shape, -1)
    targets = (prices - center[:, None]) / scale[:, None]
    months = raw[:, 0].astype(int)
    folds = month_folds(months)
    tune = [(tr, val) for tr, val in folds if months[val[0]] < FIRST_CHECK_MONTH]
    check = [(tr, val) for tr, val in folds if months[val[0]] >= FIRST_CHECK_MONTH]
    start, cutoff = FIRST_VAL_ROW, check[0][1][0]
    tune_size = cutoff - start
    oof = walk_forward(raw, prices)
    spo = oof["spo_lossless"] + oof["spo_lossy"]
    main_forecast = (spo + oof["forest"]) / 3.0

    # Hold main's robustness margins fixed for every competing forecast.
    errors = np.abs(prices - main_forecast) / scale[:, None]
    radius = np.ones_like(prices)
    for _, val in folds[1:]:
        radius[val] = errors[start:val[0]].mean(axis=0)
    kappas = (config["kappa_lossless"], config["kappa_lossy"])
    def margins(rows):
        return [k * scale[rows, None] * radius[rows] if k else None for k in kappas]

    tune_rows = slice(start, cutoff)
    all_rows = slice(start, None)
    reference = replay(main_forecast[all_rows], prices[all_rows], margins(all_rows))
    trees = config["forest"]["n_estimators"]
    seed = config["seed"]
    results = {}
    print("Change versus main during April–July", flush=True)
    for setting in SETTINGS:
        prediction = forecast_rows(features, targets, center, scale, tune, setting, seed, trees)
        forecast = (spo[tune_rows] + prediction) / 3.0
        revenue = replay(forecast, prices[tune_rows], margins(tune_rows))
        gains = (revenue - reference[:, :tune_size]).sum(axis=1)
        results[setting] = gains, prediction
        print(f"  {setting.description():45}  lossless {gains[0]:+8.2f}  "
              f"lossy {gains[1]:+8.2f}", flush=True)

    tune_score = {setting: gain.sum() for setting, (gain, _) in results.items()}
    winner = max(tune_score, key=tune_score.get)
    best_rf = max((s for s in tune_score if s.family == "RF"), key=tune_score.get)
    for setting in dict.fromkeys((winner, best_rf)):
        print(f"Selected {setting.description()}", flush=True)
        if tune_score[setting] <= 0.0:
            print("Tuning favors main. Reporting this alternative for comparison.")
        for test_seed in (seed, seed + 1, seed + 2):
            early = (results[setting][1] if test_seed == seed else
                     forecast_rows(features, targets, center, scale, tune, setting, test_seed, trees))
            later = forecast_rows(features, targets, center, scale, check, setting, test_seed, trees)
            replacement = (spo[all_rows] + np.vstack([early, later])) / 3.0
            revenue = replay(replacement, prices[all_rows], margins(all_rows))
            improvements = revenue - reference
            print(f"\nSeed {test_seed}  April–July change "
                  f"{improvements[:, :tune_size].sum(axis=1).round(2)}  August–December change "
                  f"{improvements[:, tune_size:].sum(axis=1).round(2)}", flush=True)
            if test_seed == seed:
                for month in np.unique(months[cutoff:]):
                    mask = months[start:] == month
                    print(f"  month {month:2}  change {improvements[:, mask].sum(axis=1).round(2)}")
                actual = prices[cutoff:]
                base_mae = np.abs(main_forecast[cutoff:] - actual).mean()
                replacement_mae = np.abs(replacement[tune_size:] - actual).mean()
                print(f"  price MAE  main {base_mae:.3f}  replacement {replacement_mae:.3f}", flush=True)


if __name__ == "__main__":
    main()
