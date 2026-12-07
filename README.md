# ECE4800/5280 Final Project

Energy storage scheduling in day-ahead electricity markets: `schedule_lossless` and
`schedule_lossy` take the evaluator's nine inputs and return a feasible 24 x 1 schedule.

## Method

Each day the scheduler

1. builds scale-free features from the trailing 7 days (`ess/features.py`);
2. forecasts today's 24 prices as the plain average of two methods: a small neural net
   trained end-to-end with the SPO+ loss through the scheduling LP (two nets, one through
   the lossless LP and one through the lossy LP, averaged), and a random forest trained on
   price error;
3. solves a linear program over today's 24 hours, and for the lossy battery a mixed-integer
   program whenever the convex relaxation would charge and discharge in the same hour;
4. clips the result hour by hour under the true dynamics, so the output is always feasible.

## Layout

| path | purpose |
|---|---|
| `schedule_lossless.py`, `schedule_lossy.py` | submission entry points |
| `ess/runtime.py` | run-time pipeline (forecast -> optimize -> repair) |
| `ess/battery.py` | constants, true dynamics, feasibility check, `repair` |
| `ess/data.py`, `ess/features.py` | evaluator-style inputs, normalisation, features |
| `ess/mlp.py`, `ess/spo.py` | one-hidden-layer price model; SPO+ loss and its LP oracle |
| `ess/forest.py` | random-forest price model |
| `ess/optimize.py` | scheduling LP / MILP, solved with SciPy (HiGHS) |
| `config.json` | seed, model settings |
| `validate.py`, `train.py`, `local_evaluator.py` | walk-forward validation, final fit, evaluator loop |
| `artifacts/` | fitted models the schedulers load |
| `data/` | the released CSVs |
| `docs/` | notes with the equations: data split, price forecast, scheduling and MILP, SPO+ |

`artifacts/` holds the two fitted-model files the schedulers load: `mlp.npz` (the two neural
nets) and `forest.joblib`. They are tracked and `train.py` rewrites them. `results/oof/`
holds the validation forecasts that `validate.py` caches (`--refit` recomputes them); it is
not tracked.

Gradescope upload, with the files at the root of the zip:

```sh
mkdir -p dist && git archive --format=zip -o dist/submission.zip HEAD -- . ':!docs' ':!.gitignore'
```

## Setup and reproduction

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python validate.py          # walk-forward table below (about 3 minutes, then cached)
.venv/bin/python train.py             # fit on the full year -> artifacts/
.venv/bin/python local_evaluator.py   # evaluator loop on the training year (in-sample)
```

At run time the schedulers need `numpy`, `scipy` and, for the forest, `scikit-learn` and
`joblib`; `pandas`, `torch` and `highspy` are used only by training, validation and the
local evaluator. If one of the two methods cannot be loaded the forecast is the other one;
if neither can be loaded it uses the 7-day mean of past prices. No network access, no files
outside this folder.

Random seeds: the forest uses seed 0 (`config.json`); each neural net is the average of three
networks initialised with seeds 0, 1, 2.

## Results (local validation)

Total revenue in dollars over the 275 walk-forward days (April-December), run as one closed
loop under the true battery dynamics. No day was used to fit the model that forecast it.
`±` is one standard error of the row's gap to the reference row, from the 275 daily
differences; a gap smaller than about twice the `±` could be chance.

| forecast -> scheduler | lossless | lossy |
|---|---|---|
| **7-day mean of past prices -> LP (reference, no training)** | **86,120** | **77,624** |
| neural net, SPO+ through the lossless LP -> LP | 86,774 ± 150 | 78,132 ± 157 |
| neural net, SPO+ through the lossy LP -> LP | 86,832 ± 162 | 78,389 ± 171 |
| random forest -> LP | 85,928 ± 329 | 77,583 ± 334 |
| average of the two methods -> LP (deployed) | 86,845 ± 160 | 78,464 ± 172 |

Evaluator loop on the training year (in-sample; tests plumbing and run time, not revenue):
120,606.50 lossless and 108,835.10 lossy, about 10 to 20 ms per day against a limit of 30 s
per day.

## AI assistance

The code in this repository was written with the help of Claude Code (Anthropic) working
from the team's design direction: time-series validation, predict-then-optimize, a small
neural net trained end-to-end by partial minimisation (SPO+) and averaged with a random
forest, a mixed-integer step for the lossy battery, and a robust linear program that was
tested and left out. The assistant implemented the modules, ran the experiments and drafted
the notes in `docs/`. Team members are responsible for understanding and verifying all of
it; edit this section to describe your own use accurately before submitting.

## References

* A. N. Elmachtoub and P. Grigas, "Smart 'Predict, then Optimize'", Management Science, 2022 (SPO+ loss).
* P. L. Donti, B. Amos, J. Z. Kolter, "Task-based End-to-end Model Learning in Stochastic Optimization", NeurIPS 2017.
* F. Al Taha and E. Bitar, "When are Lossy Energy Storage Optimization Models Convex?", arXiv:2403.14010.
* Software: SciPy (HiGHS), highspy, PyTorch, scikit-learn, NumPy, pandas.
