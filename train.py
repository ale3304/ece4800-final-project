"""Fit the final models on all released training data and write artifacts/.

    python train.py

  correctors.npz   the two SPO+-trained linear models (trained through the lossless and
                   the lossy scheduling LP)

Deterministic: the linear models have no randomness.
"""
import os
import time
import numpy as np

from ess.data import ROOT, build_dataset, load_config
from ess.linear import LinearCorrector


def fit_models(X, P, cfg):
    return [LinearCorrector(lossy=lossy, **cfg["linear"]).fit(X, P) for lossy in (False, True)]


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
