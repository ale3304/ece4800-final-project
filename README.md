# Approach 2 — decision-focused predict-then-optimize

**Overview.** Each day, the scheduler forecasts the 24 day-ahead prices with a linear model
(starting from yesterday's prices plus learned corrections). It then chooses the battery
schedule that earns the most under that forecast, using an LP for lossless and a MILP for
lossy, and a value for energy left at the end of the day. Finally it clips the schedule so it
is always feasible. The model is trained for revenue rather than price accuracy, using the
SPO+ loss. Compared with the previous version, only training changed. The weights are now
averaged over the last half of training and over 5 seeds, decay towards the starting model is
stronger (0.1 instead of 0.001), and the step size and epoch count are fixed (0.02, 80 epochs)
instead of chosen per fold. On the 12 nested-CV test months, revenue rose from 94.50% to
95.46% of the perfect-foresight bound for lossless (+$1,219, better in 12 of 12 months) and
from 91.97% to 92.79% for lossy (+$956, better in 11 of 12). The selected model now clearly
beats the naive forecast too: +$1,714 lossless and +$1,652 lossy, 11 of 12 months each.

## Files
| file | role |
|---|---|
| `split_data.py` | builds day-level samples + monthly nested CV splits (4 inner validation months, 7-day embargo) → `splits/` |
| `battery.py` | battery constants, batched LP (lossless exact / lossy relaxation), exact lossy MILP, feasibility repair, perfect-foresight bound |
| `dfl_core.py` | features from the 9 evaluator inputs, linear price model, `schedule_day` (forecast → optimize → repair), error handling, evaluator-style `rollout` |
| `train_dfl.py` | ridge (MSE) and naive warm starts, SPO+ decision-focused fine-tuning, CV report, final models → `models/`, `results/` |
| `schedule_lossless.py`, `schedule_lossy.py` | submission entry points (load `models/dfl_*.npz`) |
| `local_evaluator.py` | local stand-in for the Gradescope evaluator |

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install numpy==2.5.5 scipy==1.18.1
.venv/bin/python split_data.py
.venv/bin/python train_dfl.py --battery both        # ~47 min with 13 workers; writes results/ and models/
.venv/bin/python local_evaluator.py --battery both
```
Random seeds: `SEED = 0` in `train_dfl.py` (test month m uses `SEED + m`; final model uses `SEED`; sub-seeds per start, inner split and run).
Python 3.14, numpy 2.5.5, scipy 1.18.1 (HiGHS LP/MILP solvers).

## Method summary
- Predict: linear model on standardized features (today's net-load forecast and its square,
  forecast minus yesterday's realized net load, yesterday / 7-day mean / 7-day median /
  last-week prices, yesterday's forecast bias, weekday, month).
- Optimize: maximize forecast revenue + terminal value `v` for energy left at day end
  (`v` = q-quantile of last 7 days' prices, × η_out for lossy, 0 on the final day).
  Lossless: LP. Lossy: MILP with one binary/hour (the LP relaxation charges and discharges
  simultaneously at negative prices, which the real dynamics do not allow).
  The schedule is then clipped hour by hour against the exact dynamics, so it is always feasible.
- Train for revenue: SPO+ loss (Elmachtoub & Grigas 2022), Adam (step 0.02), minibatch 32,
  weight decay 0.1 towards the warm start, random initial energy per training day.
  Subgradient 2(w*(c) − w*(2ĉ − c)) needs two LPs. To reduce noise, the weights are averaged
  over the last 40 of 80 epochs and over 5 seeds (one linear model, so no extra run time).
  These settings were fixed by an experiment on the final model's inner validation months
  (Feb, May, Aug, Nov), with the test months scored once afterwards.
- Selection: nested CV. For each test month, ridge λ (by MSE) and q and warm start
  (by revenue) are chosen on four inner validation months, the model is refit on all remaining
  days, and the test month is scored once. The final model uses the same procedure on all days.
- Errors: models load at import (missing files fail immediately). A per-day error returns an
  idle schedule, prints a traceback and counts in `dfl_core.fallbacks`. `DFL_STRICT=1` raises instead;
  `local_evaluator.py` always runs strict.

## Results
See `results/summary_*.txt` (tables) and `results/cv_*.json` (details).
Caveats: the naive warm start was added after seeing test-month results of the first version
(kept in `archive_v1/`), so the same year is not fully untouched. The lossy bound is an LP
relaxation, so lossy percentages are understated.
The noise-reduction settings were chosen without the test months, but only after the test
months had been seen in earlier versions, so this is a further small optimistic bias.
Each CV month starts with a full battery.
