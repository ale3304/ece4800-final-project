"""Fit the final models on all released training data and write artifacts/.

    python train.py

  correctors.npz   the two SPO+-trained linear models (trained through the lossless and
                   the lossy scheduling LP) and the per-hour error radius of the robust LP
  forest.joblib    the random forest

The error radius is the per-hour mean absolute error of the blend's WALK-FORWARD forecasts
(validate.py), in price-scale units; in-sample errors would be far too small.
Deterministic: seed 0 for the forest; the linear models have no randomness.
"""
import os
import time
import joblib
import numpy as np

from ess.data import ROOT, build_dataset, load_config
from ess.features import scales
from ess.forest import Forest
from ess.linear import LinearCorrector
from validate import walk_forward


def fit_models(X, P, cfg):
    corrs = [LinearCorrector(lossy=lossy, **cfg["linear"]).fit(X, P) for lossy in (False, True)]
    return corrs, Forest(cfg["seed"], **cfg["forest"]).fit(X, P)


def error_radius(X, P):
    blend = np.mean(list(walk_forward(X, P).values()), axis=0)
    ok = np.isfinite(blend).all(1)
    return (np.abs(P - blend) / scales(X)[1][:, None])[ok].mean(0)


def save(corrs, forest, delta_unit, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = {"n": len(corrs), "delta_unit": delta_unit}
    for k, c in enumerate(corrs):
        out.update({f"W{k}": c.W, f"b{k}": c.b, f"mu{k}": c.mu, f"sd{k}": c.sd})
    np.savez(os.path.join(out_dir, "correctors.npz"), **out)
    joblib.dump(forest.m, os.path.join(out_dir, "forest.joblib"), compress=3)


if __name__ == "__main__":
    t = time.time()
    X, P = build_dataset()
    corrs, forest = fit_models(X, P, load_config())
    save(corrs, forest, error_radius(X, P), os.path.join(ROOT, "artifacts"))
    print(f"trained on {len(X)} days in {time.time() - t:.0f} s -> artifacts/")
