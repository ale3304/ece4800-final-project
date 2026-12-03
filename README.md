# ECE4800/5280 Final Project

Energy storage scheduling in day-ahead electricity markets: `schedule_lossless` and
`schedule_lossy` take the evaluator's nine inputs and return a feasible 24 x 1 schedule.

## Method

Each day the scheduler

1. builds scale-free features from the trailing 7 days (`ess/features.py`);
2. forecasts today's 24 prices as the average of two linear models trained end-to-end with
   the SPO+ loss through the scheduling LP (one through the lossless LP, one through the
   lossy LP) and a random forest trained on price error;
3. solves a linear program over today's 24 hours: box-robust for the lossless battery, and
   for the lossy battery a mixed-integer program whenever the convex relaxation would charge
   and discharge in the same hour;
4. clips the result hour by hour under the true dynamics, so the output is always feasible.

## Layout

| path | purpose |
|---|---|
| `schedule_lossless.py`, `schedule_lossy.py` | submission entry points |
| `ess/runtime.py` | run-time pipeline with fallbacks (forecast -> optimize -> repair) |
| `ess/battery.py` | constants, true dynamics, feasibility check, `repair` |
| `ess/data.py`, `ess/features.py` | evaluator-style inputs, normalisation, features |
| `ess/linear.py`, `ess/spo.py` | linear price model; SPO+ loss and its LP oracle |
| `ess/forest.py` | random-forest price model |
| `ess/optimize.py`, `ess/fallback_lp.py` | scheduling LP / MILP in CVXPY; SciPy fallback |
| `config.json` | seed, model settings, robustness radius |
| `validate.py`, `train.py`, `local_evaluator.py` | walk-forward validation, final fit, evaluator loop |
| `data/` | the released CSVs |
| `docs/` | notes with the equations: data split, price forecast, scheduling and MILP, SPO+ |

`artifacts/` (fitted models) and `results/` (cached validation forecasts) are generated and
not tracked. Run `train.py` before calling the schedulers, and include `artifacts/` in the
Gradescope upload.

## Setup and reproduction

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python validate.py          # walk-forward table below (about 1 minute)
.venv/bin/python train.py             # fit on the full year -> artifacts/
.venv/bin/python local_evaluator.py   # evaluator loop on the training year (in-sample)
```

At run time the schedulers need `numpy`, `scipy`, `cvxpy` and, for the forest,
`scikit-learn` and `joblib`; `pandas` and `torch` are used for training only. If the forest
cannot be loaded the forecast uses the linear models; if no fitted model can be loaded it
uses the 7-day mean of past prices; if CVXPY fails the scheduler uses SciPy's HiGHS.
No network access, no files outside this folder.

Random seeds: the forest uses seed 0 (`config.json`). The linear models are trained
full-batch from a zero start and have no randomness.

## Results (local validation)

Total revenue in dollars over the 275 walk-forward days (April-December), run as one closed
loop under the true battery dynamics. No day was used to fit the model that forecast it.
`±` is one standard error of the row's gap to the reference row, from the 275 daily
differences; a gap smaller than about twice the `±` could be chance.

| forecast -> scheduler | lossless | lossy |
|---|---|---|
| **7-day mean of past prices -> LP (reference, no training)** | **86,120** | **77,624** |
| linear model, SPO+ through the lossless LP -> LP | 86,523 ± 135 | 78,134 ± 130 |
| linear model, SPO+ through the lossy LP -> LP | 86,568 ± 141 | 78,261 ± 157 |
| random forest -> LP | 85,928 ± 329 | 77,583 ± 334 |
| blend of the three -> LP | 86,698 ± 136 | 78,463 ± 144 |
| blend -> deployed scheduler (robust LP for lossless) | 86,728 ± 133 | 78,463 ± 144 |

Evaluator loop on the training year (in-sample; tests plumbing and run time, not revenue):
120,111 lossless and 108,349 lossy, about 15 ms per day against a limit of 30 s per day.

## AI assistance

The code in this repository was written with the help of Claude Code (Anthropic) working
from the team's design direction: time-series validation, predict-then-optimize with a
linear price model, end-to-end training by partial minimisation (SPO+), a mixed-integer step
for the lossy battery and a robust linear program. The assistant implemented the modules,
ran the experiments and drafted the notes in `docs/`. Team members are responsible for
understanding and verifying all of it; edit this section to describe your own use accurately
before submitting.

## References

* A. N. Elmachtoub and P. Grigas, "Smart 'Predict, then Optimize'", Management Science, 2022 (SPO+ loss).
* P. L. Donti, B. Amos, J. Z. Kolter, "Task-based End-to-end Model Learning in Stochastic Optimization", NeurIPS 2017.
* F. Al Taha and E. Bitar, "When are Lossy Energy Storage Optimization Models Convex?", arXiv:2403.14010.
* Software: CVXPY, HiGHS, PyTorch, scikit-learn, NumPy, SciPy, pandas.
