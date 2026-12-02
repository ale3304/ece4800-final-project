"""Random-forest price forecaster on pooled per-hour rows (features.hour_features).

Trained on squared price error in normalised units, so it is the accuracy-trained
counterpart of the SPO+ models. The deployed forecast is the average of the three.
"""
import numpy as np

from .features import hour_features, scales


class Forest:
    def __init__(self, seed=0, **kw):
        self.seed, self.kw = seed, kw

    def fit(self, X, prices):
        from sklearn.ensemble import RandomForestRegressor
        cen, sc = scales(X)
        y = ((prices - cen[:, None]) / sc[:, None]).ravel()
        self.m = RandomForestRegressor(random_state=self.seed, n_jobs=-1, **self.kw)
        self.m.fit(hour_features(X), y)
        self.m.n_jobs = 1                       # single-threaded inference inside the evaluator
        return self

    def predict(self, X):
        return predict(self.m, X)


def predict(m, X):
    """Price forecast in $/MWh, N x 24, from a fitted scikit-learn forest m."""
    X = np.atleast_2d(X)
    cen, sc = scales(X)
    return m.predict(hour_features(X)).reshape(len(X), 24) * sc[:, None] + cen[:, None]
