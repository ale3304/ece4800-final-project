"""Replay a direct battery policy trained on hindsight action regret."""

import numpy as np
from scipy.linalg import solve

from ess import battery
from ess.data import build_dataset, load_config
from ess.features import local_features, scales, split_raw
from ess.optimize import solve_schedule
from validate import FIRST_VAL_ROW, month_folds, simulate, walk_forward


RIDGE_STRENGTHS = (0.01, 0.1, 1.0)
FIRST_CHECK_MONTH = 8
MAX_ORACLE_LOSS_PER_DAY = 0.20


class BatteryGrid:
    def __init__(self, levels, lossy):
        self.levels = np.asarray(levels)
        self.lossy = lossy
        eta = battery.eta(lossy)
        change = self.levels[None, :] - self.levels[:, None]
        power = np.where(change >= 0, change / eta, change * eta)
        self.start, self.end = np.where((power >= battery.P_MIN - 1e-9)
                                        & (power <= battery.P_MAX + 1e-9))
        self.power = np.clip(power[self.start, self.end], battery.P_MIN, battery.P_MAX)

    def backward(self, hourly_cost):
        """Minimize the cumulative cost over the grid from every initial state."""
        count = len(self.levels)
        values = np.zeros((battery.T + 1, count))
        choice = np.empty((battery.T, count), dtype=int)
        edges = np.full((count, count), np.inf)
        for hour in range(battery.T - 1, -1, -1):
            edges[self.start, self.end] = hourly_cost[hour] + values[hour + 1, self.end]
            choice[hour] = edges.argmin(axis=1)
            values[hour] = edges[np.arange(count), choice[hour]]
        return values, choice

    def regret(self, price):
        costs = price[:, None] * self.power
        values, _ = self.backward(costs)
        return costs + values[1:, self.end] - values[:-1, self.start]

    def plan(self, hourly_cost, initial_energy):
        _, choice = self.backward(hourly_cost)
        index = np.abs(self.levels - initial_energy).argmin()
        assert abs(self.levels[index] - initial_energy) < 1e-8
        path = [index]
        for hour in range(battery.T):
            path.append(choice[hour, path[-1]])
        change = np.diff(self.levels[path])
        eta = battery.eta(self.lossy)
        schedule = np.where(change >= 0, change / eta, change * eta)
        schedule = battery.repair(schedule, initial_energy, self.lossy, margin=0.0)
        assert battery.is_feasible(schedule, initial_energy, self.lossy)
        return schedule


def make_grid(step, lossy):
    levels = np.linspace(0, battery.S_MAX, round(battery.S_MAX / step) + 1)
    eta = battery.eta(lossy)
    # Include common full-power transitions near both energy bounds.
    gain, drop = battery.P_MAX * eta, battery.P_MIN / eta
    corners = np.array([0., battery.S_MAX])
    for _ in range(3):
        corners = np.unique(np.r_[corners, corners + gain, corners + drop,
                                  corners - gain, corners - drop])
        corners = corners[(corners >= 0) & (corners <= battery.S_MAX)]
    return BatteryGrid(np.unique(np.r_[levels, corners].round(10)), lossy)


def check_oracle(grid, prices, starts):
    shortfall = np.empty(len(prices))
    for day, (price, energy) in enumerate(zip(prices, starts)):
        exact = solve_schedule(price, energy, grid.lossy)
        discrete = grid.plan(price[:, None] * grid.power, energy)
        # The LP/MILP helper leaves a tiny feasibility margin that the grid does not need.
        shortfall[day] = max(0., battery.revenue(exact, price) - battery.revenue(discrete, price))
    return shortfall


def choose_grid(lossy, prices):
    steps = (0.25, 0.125, 0.05) if lossy else (2.5,)
    # Both energy bounds are supported by every candidate grid and are paired with the same oracle.
    starts = np.repeat([0., battery.S_MAX], len(prices))
    repeated_prices = np.tile(prices, (2, 1))
    for step in steps:
        grid = make_grid(step, lossy)
        shortfall = check_oracle(grid, repeated_prices, starts)
        print(f"Oracle grid {len(grid.levels)} states  Jan–Mar mean shortfall "
              f"${shortfall.mean():.3f} per day/start", flush=True)
        if shortfall.mean() <= MAX_ORACLE_LOSS_PER_DAY:
            break
    return grid


def policy_features(raw):
    load = split_raw(raw)["fc"]
    rank = load.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable") / (battery.T - 1)
    future_max = np.maximum.accumulate(load[:, ::-1], axis=1)[:, ::-1]
    future_min = np.minimum.accumulate(load[:, ::-1], axis=1)[:, ::-1]
    span = np.maximum(np.ptp(load, axis=1, keepdims=True), 500.)
    clock = np.broadcast_to(np.arange(battery.T) / (battery.T - 1), load.shape)
    extra = np.stack([rank, (future_max - load) / span, (load - future_min) / span, clock,
                      np.sin(2 * np.pi * clock), np.cos(2 * np.pi * clock)], axis=-1)
    return np.concatenate([local_features(raw), extra], axis=-1)


def fit_fold(features, labels, train, val, strengths):
    x = features[train].reshape(-1, features.shape[-1])
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    x = (x - center) / scale
    targets = labels[train].reshape(len(x), -1)
    intercept = targets.mean(axis=0)
    gram = x.T @ x
    rhs = x.T @ (targets - intercept)
    test = (features[val] - center) / scale
    for strength in strengths:
        weights = solve(gram + strength * len(x) * np.eye(gram.shape[0]), rhs, assume_a="pos")
        yield strength, intercept + test @ weights


def rollout(grid, costs, prices, energy):
    results = np.empty(len(prices))
    for day, (cost, price) in enumerate(zip(costs, prices)):
        schedule = grid.plan(cost, energy)
        results[day] = battery.revenue(schedule, price)
        energy = battery.trajectory(schedule, energy, grid.lossy)[-1]
    return results, energy


def compare_policy(grid, features, prices, labels, folds, months, reference, anchor=None):
    split = next(i for i, (_, val) in enumerate(folds) if months[val[0]] == FIRST_CHECK_MONTH)
    tune = folds[:split]
    check = folds[split:]
    gain = dict.fromkeys(RIDGE_STRENGTHS, 0.)
    energy = dict.fromkeys(RIDGE_STRENGTHS, battery.S_MAX)
    for train, val in tune:
        for strength, costs in fit_fold(features, labels, train, val, RIDGE_STRENGTHS):
            if anchor is not None:
                costs += anchor[val]
            revenue, energy[strength] = rollout(grid, costs, prices[val], energy[strength])
            gain[strength] += (revenue - reference[val]).sum()

    chosen = max(gain, key=gain.get)
    for strength, delta in gain.items():
        print(f"April–July  ridge {strength:.2f}  change ${delta:+,.2f}")
    print(f"Selected ridge {chosen:.2f}")
    revenue_total, reference_total = 0., 0.
    state = energy[chosen]
    for train, val in check:
        _, costs = next(fit_fold(features, labels, train, val, [chosen]))
        if anchor is not None:
            costs += anchor[val]
        revenue, state = rollout(grid, costs, prices[val], state)
        delta = revenue.sum() - reference[val].sum()
        print(f"  month {months[val[0]]:2}  change ${delta:+,.2f}")
        revenue_total += revenue.sum()
        reference_total += reference[val].sum()
    print(f"August–December  main ${reference_total:,.2f}  policy ${revenue_total:,.2f}  "
          f"change ${revenue_total - reference_total:+,.2f}", flush=True)


def main():
    raw, prices = build_dataset()
    price_scale = scales(raw)[1]
    features = policy_features(raw)
    historical_mean = split_raw(raw)["ppr"].mean(axis=1)
    months = raw[:, 0].astype(int)
    folds = month_folds(months)
    blend = np.mean(list(walk_forward(raw, prices).values()), axis=0)
    start = FIRST_VAL_ROW
    radius = np.ones_like(prices)
    errors = np.abs(prices - blend) / price_scale[:, None]
    for _, val in folds[1:]:
        radius[val] = errors[start:val[0]].mean(axis=0)

    config = load_config()
    for name, lossy in (("lossless", False), ("lossy", True)):
        print(f"\n{name}", flush=True)
        grid = choose_grid(lossy, prices[:start])
        kappa = config[f"kappa_{name}"]
        margin = kappa * price_scale[start:, None] * radius[start:] if kappa else None
        reference = np.full(len(prices), np.nan)
        reference[start:] = simulate(blend[start:], prices[start:], lossy, margin)
        labels = np.stack([grid.regret(price / scale) for price, scale in zip(prices, price_scale)])
        print("Direct action regret")
        compare_policy(grid, features, prices, labels, folds, months, reference)
        anchor = np.stack([grid.regret(price / scale)
                           for price, scale in zip(historical_mean, price_scale)])
        anchor_revenue, _ = rollout(grid, anchor[start:], prices[start:], battery.S_MAX)
        check = months[start:] >= FIRST_CHECK_MONTH
        print(f"Seven-day mean grid policy alone, August–December  "
              f"${anchor_revenue[check].sum():,.2f}")
        print("Action regret correction relative to the seven-day mean")
        compare_policy(grid, features, prices, labels - anchor, folds, months, reference, anchor)
        shortfall = check_oracle(grid, prices[start:], np.zeros(len(prices) - start))
        print(f"April–December oracle grid shortfall, empty initial state each day "
              f"${shortfall.sum():,.2f} total; max ${shortfall.max():,.2f}", flush=True)


if __name__ == "__main__":
    main()
