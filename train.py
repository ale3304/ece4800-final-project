# Fit the final models on all training data -> artifacts/ (mlp.npz, forest.joblib).
#   python train.py
import os
import time
import joblib
import numpy as np

from ess.data import ROOT, build_dataset, load_config
from ess.forest import Forest
from ess.mlp import MLPCorrector


def fit_models(X, P, cfg):
    nets = [MLPCorrector(lossy=lossy, **cfg["mlp"]).fit(X, P) for lossy in (False, True)]
    return nets, Forest(cfg["seed"], **cfg["forest"]).fit(X, P)


def save(nets, forest, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = {"n": len(nets)}
    for k, c in enumerate(nets):
        out.update({f"{a}{k}": getattr(c, a) for a in ("W1", "b1", "w2", "b2", "b", "mu", "sd")})
    np.savez(os.path.join(out_dir, "mlp.npz"), **out)
    joblib.dump(forest.m, os.path.join(out_dir, "forest.joblib"), compress=3)


if __name__ == "__main__":
    t = time.time()
    X, P = build_dataset()
    nets, forest = fit_models(X, P, load_config())
    save(nets, forest, os.path.join(ROOT, "artifacts"))
    print(f"trained on {len(X)} days in {time.time() - t:.0f} s -> artifacts/")
