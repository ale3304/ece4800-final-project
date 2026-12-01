# Approach 2 — decision-focused predict-then-optimize

## Files
| file | role |
|---|---|
| `split_data.py` | builds day-level samples + 12 blocked monthly CV folds (test month, previous month as validation, 7-day embargo) → `splits/` |
| `battery.py` | battery constants, batched LP (lossless exact / lossy relaxation), exact lossy MILP, feasibility repair, perfect-foresight bound |
| `dfl_core.py` | features from the 9 evaluator inputs, linear price model, `schedule_day` (forecast → optimize → repair) |
| `train_dfl.py` | ridge (MSE) and naive warm starts, SPO+ decision-focused fine-tuning, CV report, final models → `models/`, `results/` |
| `schedule_lossless.py`, `schedule_lossy.py` | submission entry points (load `models/dfl_*.npz`) |
| `local_evaluator.py` | local stand-in for the Gradescope evaluator |

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install numpy==2.5.5 scipy==1.18.1
.venv/bin/python split_data.py
.venv/bin/python train_dfl.py --battery both        # ~3 min on 12 cores; writes results/ and models/
.venv/bin/python local_evaluator.py --battery both
```
Random seeds: `SEED = 0` in `train_dfl.py` (fold k uses `SEED + k`; final model uses `SEED`).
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
- Train for revenue: SPO+ loss (Elmachtoub & Grigas 2022) + α·MSE, Adam, minibatch 32,
  random initial energy per training day. Subgradient 2(w*(c) − w*(2ĉ − c)) needs two LPs.
- Selection: per fold, ridge λ by validation MSE; warm start (ridge or naive "yesterday's
  prices"), q, α and epoch by validation-month revenue; test month only for reporting.

## CV results (test months, % of perfect-foresight revenue)
See `results/cv_log.txt` and `results/cv_*.json` (per-fold choices and validation curves).
