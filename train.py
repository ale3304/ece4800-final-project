# Fit the final models on all training data -> artifacts/ (correctors.npz, mlp.npz, forest.joblib).
#   python train.py
import os
import time
import joblib
import numpy as np

from ess.data import ROOT, build_dataset, load_config
from ess.features import scales
from ess.forest import Forest
from ess.linear import LinearCorrector
from ess.mlp import MLPCorrector
from validate import walk_forward, blend


def fit_models(X, P, cfg):
    corrs = [LinearCorrector(lossy=lossy, **cfg["linear"]).fit(X, P) for lossy in (False, True)]
    nets = [MLPCorrector(lossy=lossy, **cfg["mlp"]).fit(X, P) for lossy in (False, True)]
    return corrs, nets, Forest(cfg["seed"], **cfg["forest"]).fit(X, P)


# per-hour error of the walk-forward blend (in-sample error would be too small)
def error_radius(X, P):
    mix = blend(walk_forward(X, P))
    ok = np.isfinite(mix).all(1)
    return (np.abs(P - mix) / scales(X)[1][:, None])[ok].mean(0)


def save(corrs, nets, forest, delta_unit, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = {"n": len(corrs), "delta_unit": delta_unit}
    for k, c in enumerate(corrs):
        out.update({f"W{k}": c.W, f"b{k}": c.b, f"mu{k}": c.mu, f"sd{k}": c.sd})
    np.savez(os.path.join(out_dir, "correctors.npz"), **out)
    out = {"n": len(nets)}
    for k, c in enumerate(nets):
        out.update({f"{a}{k}": getattr(c, a) for a in ("W1", "b1", "w2", "b2", "b", "mu", "sd")})
    np.savez(os.path.join(out_dir, "mlp.npz"), **out)
    joblib.dump(forest.m, os.path.join(out_dir, "forest.joblib"), compress=3)


if __name__ == "__main__":
    t = time.time()
    X, P = build_dataset()
    corrs, nets, forest = fit_models(X, P, load_config())
    save(corrs, nets, forest, error_radius(X, P), os.path.join(ROOT, "artifacts"))
    print(f"trained on {len(X)} days in {time.time() - t:.0f} s -> artifacts/")
