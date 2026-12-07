# ECE4800/5280 Final Project

Energy storage scheduling in day-ahead electricity markets: `schedule_lossless` and
`schedule_lossy` take the evaluator's nine inputs and return a feasible 24 x 1 schedule.

## Method

Each day the scheduler

1. builds scale-free features from the trailing 7 days (`ess/features.py`);
2. forecasts today's 24 prices as 0.7 x a small neural net + 0.3 x a random forest (`blend`
   in `config.json`). The net is trained end-to-end with the SPO+ loss through the scheduling
   LP, as a pair (one through the lossless LP, one through the lossy LP, averaged); the
   forest is trained on price error;
3. solves a linear program over today's 24 hours, and for the lossy battery a mixed-integer
   program whenever the convex relaxation would charge and discharge in the same hour;
4. clips the result hour by hour under the true dynamics, so the output is always feasible.

During an evaluation run the models are refitted as days go by (`ess/online.py`; the
handout allows updating models from information the evaluator supplies). Each day's inputs
are kept, and the next day's input carries that day's realized prices, so every day seen
becomes a training row. Every 14 new rows (`refit_days` in `config.json`) the nets and the
forest are refitted on the latest 365 days (training year + days seen, `refit_window`), one
step per day so no call runs long: net (lossless), net (lossy), forest. `refit_days: 0`
turns it off.

## Layout

| path | purpose |
|---|---|
| `schedule_lossless.py`, `schedule_lossy.py` | submission entry points |
| `ess/runtime.py` | run-time pipeline (forecast -> optimize -> repair) |
| `ess/battery.py` | constants, true dynamics, feasibility check, `repair` |
| `ess/data.py`, `ess/features.py` | evaluator-style inputs, normalisation, features |
| `ess/mlp.py`, `ess/spo.py` | one-hidden-layer price model; SPO+ loss and its LP oracle |
| `ess/forest.py` | random-forest price model |
| `ess/online.py` | refitting the models during an evaluation run |
| `ess/optimize.py` | scheduling LP / MILP, solved with SciPy (HiGHS) |
| `config.json` | seed, model settings, blend weights, refit interval and window |
| `validate.py`, `train.py`, `local_evaluator.py` | walk-forward validation, final fit, evaluator loop |
| `artifacts/` | fitted models the schedulers load |
| `data/` | the released CSVs |
| `docs/` | notes with the equations: data split, price forecast, scheduling and MILP, SPO+, the neural net and the forest (Note 5 short, Note 5b in depth); `docs/figures/` holds their figures and `make_figures.py`, which draws them |
| `experiment_*.py` | exploratory experiments written against earlier versions; not used by the schedulers |

`artifacts/` holds the two fitted-model files the schedulers load: `mlp.npz` (the two neural
nets) and `forest.joblib`. They are tracked and `train.py` rewrites them. `results/oof/`
holds the validation forecasts that `validate.py` caches (`--refit` recomputes them); it is
not tracked.

Gradescope upload, with the files at the root of the zip:

```sh
mkdir -p dist && git archive --format=zip -o dist/submission.zip HEAD -- . ':!docs' ':!.gitignore' ':!experiment_*.py' ':!submission.zip'
```

## Setup and reproduction

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python validate.py          # walk-forward table below (about 3 minutes, then cached)
.venv/bin/python train.py             # fit on the full year -> artifacts/
.venv/bin/python local_evaluator.py   # evaluator loop on the training year (in-sample)
.venv/bin/python docs/figures/make_figures.py   # figures of the notes (needs matplotlib)
```

At run time the schedulers need `numpy`, `scipy` and, for the forest, `scikit-learn` and
`joblib`, plus `torch` and `highspy` to refit the nets during a run (without them the fitted
nets stay in use); `pandas` is used only by the local evaluator. If one of the two methods cannot be loaded the forecast is the other one; if
neither can be loaded it uses the 7-day mean of past prices. A missing (NaN or infinite)
input value is replaced by the same hour's mean over the other days of that input (for
today's net-load forecast, over the past forecasts); only if a past-week input is missing
entirely does the day fall back to the zero schedule. No network access, no files outside
this folder.

Refitting reads `data/` and keeps its state in memory: one per battery, started from the
fitted artifacts, and restarted from them whenever a call is not the day after the previous
one (new run, skipped day, new process). A failed refit step keeps the model in use, and a
step slower than 20 s turns refitting off for the rest of the run.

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
| net 0.7 + forest 0.3 -> LP (deployed) | 86,970 ± 156 | 78,512 ± 160 |

Evaluator loop on the training year (in-sample; tests plumbing and run time, not revenue),
with refitting on: 120,309.86 lossless and 108,508.85 lossy. Most calls take a few
milliseconds; a refit step takes about 7 to 15 s for a net and about 1 s for the forest, so
the average is about 1.4 s per day against a limit of 30 s per day.

Other experiments:

* Blend weights. The net's weight w (forest 1 - w) was searched over 0, 0.1, ..., 1 on these
  days; w = 0.7 was best on both batteries. The equal average earns 86,845 ± 63 lossless and
  78,464 ± 62 lossy, `±` against the deployed blend (86,970 and 78,512). On the four other
  validation splits of Note 1 the deployed blend is higher than the equal average in six of
  eight totals and lower in two, never by more than about two standard errors. The weight
  was chosen on the same walk-forward days, so that gap is somewhat optimistic.
* Refitting during a run, tested as it runs: models fitted on January-March, then
  April-December through the evaluator loop, refits using only the days before each call.
  Frozen models earned 86,513 lossless and 78,072 lossy; refitting every 14 days 86,884 ± 109
  and 78,433 ± 102 (`±` against the frozen run); every 7 days 86,877 ± 111 and 78,486 ± 105;
  every 28 days 86,912 ± 108 and 78,459 ± 104. The slowest call took 12.9 s. This measures
  the value of adding months of new data to winter-only models; starting from a full
  training year, the gain under grading is likely smaller and could not be measured with
  the released data.
* Other net sizes, measured with w = 0.7 (`±` against 16 units, 86,970 and 78,512): 4 units
  86,747 ± 95 and 78,437 ± 88; 8 units 86,905 ± 45 and 78,472 ± 47; 32 units 86,893 ± 65 and
  78,408 ± 49. Deeper nets (2 x 16, 3 x 16, 2 x 32) also earned less than the single 16-unit
  layer (2 x 16: 86,866 ± 85 and 78,441 ± 71).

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
