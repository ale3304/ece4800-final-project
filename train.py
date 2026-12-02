"""Fit the final model on all released training data and write artifacts/.

    python train.py

  correctors.npz   weights of the linear price model (ess/linear.py)

Deterministic: the linear model has no randomness.
"""
import os
import time
import numpy as np

from ess.data import ROOT, build_dataset, load_config
from ess.linear import LinearCorrector


def fit_models(X, P, cfg):
    return [LinearCorrector(**cfg["linear"]).fit(X, P)]


def save(corrs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = {"n": len(corrs)}
    for k, c in enumerate(corrs):
        out.update({f"W{k}": c.W, f"b{k}": c.b, f"mu{k}": c.mu, f"sd{k}": c.sd})
    np.savez(os.path.join(out_dir, "correctors.npz"), **out)


if __name__ == "__main__":
    t = time.time()
    X, P = build_dataset()
    save(fit_models(X, P, load_config()), os.path.join(ROOT, "artifacts"))
    print(f"trained on {len(X)} days in {time.time() - t:.0f} s -> artifacts/")
