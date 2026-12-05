"""Replay scenario regret dispatch on main's cached walk-forward forecasts."""

from itertools import product

import cvxpy as cp
import numpy as np

from ess import battery
from ess.data import build_dataset, load_config
from ess.features import scales
from ess.optimize import solve_schedule
from validate import FIRST_VAL_ROW, month_folds, walk_forward


RISK_WEIGHTS = (0.1, 0.3, 1.0)
BOX_SHARES = (0.0, 1.0)
FIRST_CHECK_MONTH = 8
N_COMPONENTS = 4
N_SCENARIOS = 1 + 2 * N_COMPONENTS


def scenario_forecasts(blend, prices, scale, folds):
    """Select full historical errors from opposite tails along four principal directions."""
    residuals = (prices - blend) / scale[:, None]
    scenarios = np.full((len(blend), N_SCENARIOS, battery.T), np.nan)
    first = FIRST_VAL_ROW
    for _, val in folds[1:]:
        history = residuals[first:val[0]]
        history = history - history.mean(axis=0)
        _, _, directions = np.linalg.svd(history, full_matrices=False)
        scores = history @ directions[:N_COMPONENTS].T
        order = np.argsort(scores, axis=0)
        indices = np.rint(np.array([.1, .9]) * (len(history) - 1)).astype(int)
        representatives = history[order[indices].ravel()]
        errors = np.vstack([np.zeros(battery.T), representatives])
        scenarios[val] = blend[val, None, :] + scale[val, None, None] * errors
    return scenarios


class RegretProblem:
    def __init__(self, lossy, integer):
        t = battery.T
        eta = battery.eta(lossy)
        self.nominal = cp.Parameter(t)
        self.margin = cp.Parameter(t, nonneg=True)
        self.scenarios = cp.Parameter((N_SCENARIOS, t))
        self.oracle = cp.Parameter(N_SCENARIOS)
        self.weight = cp.Parameter(nonneg=True)
        self.initial_energy = cp.Parameter(nonneg=True)
        self.charge = cp.Variable(t, nonneg=True)
        self.discharge = cp.Variable(t, nonneg=True)
        c, d = self.charge, self.discharge
        p = c - d
        energy = cp.Variable(t + 1)
        regret = cp.Variable(nonneg=True)
        constraints = [
            energy[0] == self.initial_energy,
            energy[1:] == energy[:-1] + eta * c - d / eta,
            energy >= 0, energy <= battery.S_MAX,
            c <= battery.P_MAX, d <= -battery.P_MIN,
            regret >= self.oracle + self.scenarios @ p,
        ]
        if integer:
            mode = cp.Variable(t, boolean=True)
            constraints += [c <= battery.P_MAX * mode, d <= -battery.P_MIN * (1 - mode)]
        objective = self.nominal @ p + self.margin @ (c + d) + self.weight * regret
        self.problem = cp.Problem(cp.Minimize(objective), constraints)

    def solve(self, forecast, scenarios, oracle, initial_energy, margin, weight):
        self.nominal.value = (1 - weight) * forecast
        self.scenarios.value = scenarios
        self.oracle.value = oracle
        self.initial_energy.value = float(np.clip(initial_energy, 0., battery.S_MAX))
        self.margin.value = margin
        self.weight.value = weight
        self.problem.solve(solver=cp.HIGHS)
        if self.problem.status != cp.OPTIMAL:
            raise RuntimeError(f"Scenario dispatch failed: {self.problem.status}")
        return self.charge.value, self.discharge.value


class Dispatcher:
    def __init__(self, blend, scenarios, margin, lossy):
        self.blend = blend
        self.scenarios = scenarios
        self.margin = margin
        self.lossy = lossy
        self.relaxed = RegretProblem(lossy, integer=False)
        self.integer = RegretProblem(lossy, integer=True) if lossy else None
        self.oracle_cache = {}

    def scenario_optima(self, day, energy):
        key = day, energy
        if key not in self.oracle_cache:
            scenarios = self.scenarios[day]
            schedule = [solve_schedule(price, energy, self.lossy) for price in scenarios]
            self.oracle_cache[key] = -np.einsum("ij,ij->i", scenarios, schedule)
        return self.oracle_cache[key]

    def schedule(self, day, energy, setting):
        forecast = self.blend[day]
        if setting is None or not np.isfinite(self.scenarios[day, 0, 0]):
            margin = self.margin[day]
            return solve_schedule(forecast, energy, self.lossy, margin if margin.any() else None)
        weight, box = setting
        oracle = self.scenario_optima(day, energy)
        inputs = forecast, self.scenarios[day], oracle, energy, box * self.margin[day], weight
        charge, discharge = self.relaxed.solve(*inputs)
        if self.lossy and np.any(np.minimum(charge, discharge) > 1e-6):
            charge, discharge = self.integer.solve(*inputs)
        return battery.repair(charge - discharge, energy, self.lossy)


def rollout(dispatch, prices, rows, energy, setting=None):
    revenue = np.empty(len(rows))
    for index, day in enumerate(rows):
        schedule = dispatch.schedule(day, energy, setting)
        assert battery.is_feasible(schedule, energy, dispatch.lossy, tol=0.)
        revenue[index] = battery.revenue(schedule, prices[day])
        energy = battery.trajectory(schedule, energy, dispatch.lossy)[-1]
    return revenue, energy


def evaluate(blend, scenarios, prices, months, margin, lossy):
    label = "lossy" if lossy else "lossless"
    print(f"\n{label}", flush=True)
    dispatch = Dispatcher(blend, scenarios, margin, lossy)
    rows = np.arange(FIRST_VAL_ROW, len(prices))
    tune = rows[months[rows] < FIRST_CHECK_MONTH]
    check = rows[months[rows] >= FIRST_CHECK_MONTH]
    reference_tune, end = rollout(dispatch, prices, tune, battery.S_MAX)
    reference_check, _ = rollout(dispatch, prices, check, end)
    settings = product(RISK_WEIGHTS, (0.,) if lossy else BOX_SHARES)
    results = {}
    for setting in settings:
        revenue, end = rollout(dispatch, prices, tune, battery.S_MAX, setting)
        gain = (revenue - reference_tune).sum()
        results[setting] = (gain, end)
        print(f"  Apr–Jul  scenario weight {setting[0]:.1f}  box share {setting[1]:.0f}  "
              f"change {gain:+.2f}", flush=True)
    selected = max(results, key=lambda setting: results[setting][0])
    gain, end = results[selected]
    if gain <= 0:
        print("Tuning favors main. Reporting the best scenario variant for comparison.")
    revenue, _ = rollout(dispatch, prices, check, end, selected)
    differences = revenue - reference_check
    for month in np.unique(months[check]):
        change = differences[months[check] == month].sum()
        print(f"  month {month:2}  change {change:+8.2f}")
    print(f"  Aug–Dec  main ${reference_check.sum():,.2f}  scenario ${revenue.sum():,.2f}  "
          f"change ${differences.sum():+,.2f}", flush=True)


def main():
    raw, prices = build_dataset()
    scale = scales(raw)[1]
    months = raw[:, 0].astype(int)
    folds = month_folds(months)
    blend = np.mean(list(walk_forward(raw, prices).values()), axis=0)
    scenarios = scenario_forecasts(blend, prices, scale, folds)
    errors = np.abs(prices - blend) / scale[:, None]
    radius = np.ones_like(prices)
    for _, val in folds[1:]:
        radius[val] = errors[FIRST_VAL_ROW:val[0]].mean(axis=0)
    config = load_config()
    for name, lossy in (("lossless", False), ("lossy", True)):
        margin = config[f"kappa_{name}"] * scale[:, None] * radius
        evaluate(blend, scenarios, prices, months, margin, lossy)


if __name__ == "__main__":
    main()
