"""Walk-forward test of choosing between the blend's schedule and one alternative."""

from dataclasses import dataclass

import numpy as np

from ess import battery
from ess.data import build_dataset, load_config
from ess.features import scales, split_raw
from ess.optimize import solve_schedule
from validate import FIRST_VAL_ROW, month_folds, walk_forward


ALTERNATIVES = ("spo_lossless", "spo_lossy", "forest", "7-day mean")
THRESHOLDS = (0.0, 1.0, 2.0, 5.0)
SPREAD_STRENGTHS = (0.25, 0.5, 1.0)
TUNE_MONTHS = (6, 7)
FIRST_CHECK_MONTH = 8
RIDGE = 0.25
MIN_ACTION_DIFFERENCE = 1e-4


@dataclass
class SelectorData:
    prices: np.ndarray
    months: np.ndarray
    scale: np.ndarray
    blend: np.ndarray
    forecasts: dict
    load_contrast: np.ndarray
    radius: np.ndarray
    curve_features: np.ndarray


def load_experiment():
    raw, prices = build_dataset()
    forecasts = walk_forward(raw, prices)
    blend = np.mean(list(forecasts.values()), axis=0)
    months = raw[:, 0].astype(int)
    scale = scales(raw)[1]
    errors = np.abs(prices - blend) / scale[:, None]
    radius = np.ones_like(prices)
    first = FIRST_VAL_ROW
    for _, val in month_folds(months):
        if val[0] > first:
            radius[val] = errors[first:val[0]].mean(axis=0)

    inputs = split_raw(raw)
    forecasts["7-day mean"] = inputs["ppr"].mean(axis=1)
    past_load = inputs["pfc"].reshape(len(raw), -1)
    load_scale = np.maximum(past_load.std(axis=1), 500.0)
    contrast = (inputs["fc"] - inputs["pfc"].mean(axis=1)) / load_scale[:, None]
    load_shape = (inputs["fc"] - inputs["fc"].mean(axis=1, keepdims=True)) / load_scale[:, None]
    ramp = np.diff(load_shape, axis=1, prepend=load_shape[:, :1])
    lag_shape = (inputs["ppr"][:, 0] - forecasts["7-day mean"]) / scale[:, None]
    curve_features = np.stack([contrast, load_shape, ramp, lag_shape], axis=-1)
    curve_features -= curve_features.mean(axis=1, keepdims=True)
    return SelectorData(prices, months, scale, blend, forecasts, contrast, radius, curve_features)


class Dispatch:
    def __init__(self, data, lossy, kappa):
        self.data = data
        self.lossy = lossy
        self.delta = kappa * data.scale[:, None] * data.radius if kappa else None
        self.cache = {}

    def schedule(self, row, energy, source="blend"):
        key = row, energy, source
        if key not in self.cache:
            forecast = self.data.blend if source == "blend" else self.data.forecasts[source]
            self.cache[key] = self.solve(row, energy, forecast[row])
        return self.cache[key]

    def solve(self, row, energy, forecast):
        delta = None if self.delta is None else self.delta[row]
        schedule = solve_schedule(forecast, energy, self.lossy, delta)
        assert battery.is_feasible(schedule, energy, self.lossy)
        return schedule

    def comparison(self, row, base, alternative, source):
        difference = alternative - base
        scale = self.data.scale[row]
        blend = self.data.blend[row]
        proposal = self.data.forecasts[source][row]
        return np.array([
            np.abs(difference).sum() / 2,
            -(blend @ difference) / scale,
            -((proposal - blend) @ difference) / scale,
            -(self.data.load_contrast[row] @ difference),
        ])


def fit_selector(features, gains):
    x = np.asarray(features)
    y = np.asarray(gains)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-4)
    z = (x - center) / scale
    intercept = y.mean()
    weights = np.linalg.solve(z.T @ z + RIDGE * len(z) * np.eye(z.shape[1]),
                              z.T @ (y - intercept))
    return center, scale, intercept, weights


def rollout(dispatch, rows, energy, source=None, model=None, threshold=np.inf, price_curve=None):
    data = dispatch.data
    revenue, switches, features, gains = [], [], [], []
    for row in rows:
        base = (dispatch.schedule(row, energy) if price_curve is None
                else dispatch.solve(row, energy, price_curve[row]))
        schedule = base
        switched = False
        if source is not None:
            alternative = dispatch.schedule(row, energy, source)
            difference = alternative - base
            if np.abs(difference).sum() > MIN_ACTION_DIFFERENCE:
                feature = dispatch.comparison(row, base, alternative, source)
                features.append(feature)
                gains.append(-(data.prices[row] @ difference) / data.scale[row])
                if model is not None:
                    center, sd, intercept, weights = model
                    predicted_gain = (intercept + ((feature - center) / sd) @ weights) * data.scale[row]
                    if predicted_gain > threshold:
                        schedule = alternative
                        switched = True
        revenue.append(battery.revenue(schedule, data.prices[row]))
        switches.append(switched)
        energy = battery.trajectory(schedule, energy, dispatch.lossy)[-1]
    return np.asarray(revenue), np.asarray(switches), energy, features, gains


def fit_spread(dispatch, rows):
    data = dispatch.data
    discount = battery.eta(dispatch.lossy) ** 2
    energy = battery.S_MAX
    time_order = np.triu(np.ones((battery.T, battery.T), dtype=bool), k=1)
    gram = np.zeros((data.curve_features.shape[-1],) * 2)
    target = np.zeros(len(gram))
    days_with_pairs = 0
    for row in rows:
        base = dispatch.schedule(row, energy)
        plans = [base, *(dispatch.schedule(row, energy, source) for source in ALTERNATIVES)]
        moved = np.ptp(plans, axis=0) > 0.05
        pair_mask = np.zeros_like(time_order)
        for plan in plans:
            pair_mask |= (plan[:, None] > 0.05) & (plan[None, :] < -0.05)
        buy, sell = np.where(pair_mask & time_order & (moved[:, None] | moved[None, :]))
        if buy.size:
            features = data.curve_features[row]
            x = discount * features[sell] - features[buy]
            errors = (data.prices[row] - data.blend[row]) / data.scale[row]
            y = discount * errors[sell] - errors[buy]
            # Give each trading day equal weight even when one day has more eligible pairs.
            gram += (x.T @ x) / buy.size
            target += (x.T @ y) / buy.size
            days_with_pairs += 1
        energy = battery.trajectory(base, energy, dispatch.lossy)[-1]
    penalty = RIDGE * max(1, days_with_pairs) * np.eye(len(gram))
    weights = np.linalg.solve(gram + penalty, target)
    return (data.curve_features @ weights) * data.scale[:, None]


def run_spread(dispatch, rows, baseline, energy_at_month):
    months = dispatch.data.months
    blend = dispatch.data.blend
    tuning = dict.fromkeys(SPREAD_STRENGTHS, 0.0)
    for month in TUNE_MONTHS:
        train = rows[months[rows] < month]
        val = rows[months[rows] == month]
        correction = fit_spread(dispatch, train)
        for strength in SPREAD_STRENGTHS:
            rev, *_ = rollout(dispatch, val, energy_at_month[month],
                              price_curve=blend + strength * correction)
            tuning[strength] += (rev - baseline[val]).sum()
    print("Spread correction, June–July tuning")
    for strength, gain in tuning.items():
        print(f"  strength {strength:4.2f}  change {gain:+.2f}")
    strength = max(tuning, key=tuning.get)
    if tuning[strength] <= 0:
        print("Tuning selects the original blend. Held-out spread scores are diagnostic.")
    train = rows[months[rows] < FIRST_CHECK_MONTH]
    check = rows[months[rows] >= FIRST_CHECK_MONTH]
    curve = blend + strength * fit_spread(dispatch, train)
    rev, *_ = rollout(dispatch, check, energy_at_month[FIRST_CHECK_MONTH], price_curve=curve)
    difference = rev - baseline[check]
    for month in np.unique(months[check]):
        mask = months[check] == month
        print(f"  month {month:2}  change {difference[mask].sum():+8.2f}")
    print(f"August–December  baseline ${baseline[check].sum():,.2f}  "
          f"spread ${rev.sum():,.2f}  change {difference.sum():+.2f}")


def run_battery(data, lossy, kappa):
    dispatch = Dispatch(data, lossy, kappa)
    rows = np.arange(FIRST_VAL_ROW, len(data.prices))
    energy_at_month = {}
    baseline = np.full(len(data.prices), np.nan)
    energy = battery.S_MAX
    for month in np.unique(data.months[rows]):
        month_rows = rows[data.months[rows] == month]
        energy_at_month[month] = energy
        baseline[month_rows], _, energy, _, _ = rollout(dispatch, month_rows, energy)

    tuning = {}
    for source in ALTERNATIVES:
        for threshold in THRESHOLDS:
            tuning[source, threshold] = (0.0, 0)
        for month in TUNE_MONTHS:
            train = rows[data.months[rows] < month]
            val = rows[data.months[rows] == month]
            _, _, _, features, gains = rollout(dispatch, train, battery.S_MAX, source)
            model = fit_selector(features, gains)
            for threshold in THRESHOLDS:
                revenue, switches, *_ = rollout(dispatch, val, energy_at_month[month],
                                                source, model, threshold)
                gain, count = tuning[source, threshold]
                tuning[source, threshold] = (gain + (revenue - baseline[val]).sum(),
                                             count + switches.sum())

    label = "lossy" if lossy else "lossless"
    print(f"\n{label}  April–December baseline ${baseline[rows].sum():,.2f}")
    print("June–July tuning, best threshold per alternative")
    for source in ALTERNATIVES:
        threshold = max(THRESHOLDS, key=lambda value: tuning[source, value])
        gain, count = tuning[source, threshold]
        print(f"  {source:13} threshold ${threshold:.0f}  change {gain:+.2f}  switches {count}")

    active = [key for key, (_, count) in tuning.items() if count]
    if not active:
        print("No fitted selector switched during tuning.")
        run_spread(dispatch, rows, baseline, energy_at_month)
        return
    source, threshold = max(active, key=lambda key: tuning[key][0])
    tune_gain, tune_switches = tuning[source, threshold]
    print(f"Best active candidate: {source}, threshold ${threshold:.0f}, "
          f"tuning change {tune_gain:+.2f} over {tune_switches} switches")
    if tune_gain <= 0:
        print("Tuning selects the original blend. Held-out candidate scores are diagnostic.")

    train = rows[data.months[rows] < FIRST_CHECK_MONTH]
    check = rows[data.months[rows] >= FIRST_CHECK_MONTH]
    _, _, _, features, gains = rollout(dispatch, train, battery.S_MAX, source)
    model = fit_selector(features, gains)
    revenue, switches, *_ = rollout(dispatch, check, energy_at_month[FIRST_CHECK_MONTH],
                                    source, model, threshold)
    difference = revenue - baseline[check]
    for month in np.unique(data.months[check]):
        mask = data.months[check] == month
        print(f"  month {month:2}  change {difference[mask].sum():+8.2f}  switches {switches[mask].sum():3}")
    print(f"August–December  baseline ${baseline[check].sum():,.2f}  "
          f"candidate ${revenue.sum():,.2f}  change {difference.sum():+.2f}  switches {switches.sum()}")
    run_spread(dispatch, rows, baseline, energy_at_month)


if __name__ == "__main__":
    dataset = load_experiment()
    config = load_config()
    run_battery(dataset, False, config["kappa_lossless"])
    run_battery(dataset, True, config["kappa_lossy"])
