# Fit the final models on all training data -> artifacts/ (mlp.npz, forest.joblib).
#   python train.py
import os
import time
import joblib
import numpy as np

from ess.data import ART_DIR, build_dataset, load_config
from ess.forest import Forest
from ess.mlp import MLP, WEIGHTS


def fit_models(X, P, cfg):
    nets = [MLP(lossy=lossy, **cfg["mlp"]).fit(X, P) for lossy in (False, True)]
    return nets, Forest(cfg["seed"], **cfg["forest"]).fit(X, P)


def save(nets, forest):
    os.makedirs(ART_DIR, exist_ok=True)
    out = {"n": len(nets)}
    for k, c in enumerate(nets):
        out.update({f"{a}{k}": getattr(c, a) for a in WEIGHTS})
    np.savez(os.path.join(ART_DIR, "mlp.npz"), **out)
    joblib.dump(forest.m, os.path.join(ART_DIR, "forest.joblib"), compress=3)


if __name__ == "__main__":
    t = time.time()
    X, P = build_dataset()
    save(*fit_models(X, P, load_config()))
    print(f"trained on {len(X)} days in {time.time() - t:.0f} s -> artifacts/")
