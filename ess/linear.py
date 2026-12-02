"""Linear next-day price forecaster: a learned correction of the 7-day mean price profile.

        forecast_h = mean7_h + z_h^T w + b_h            (normalised units, features.scales)

z_h are the 15 standardised local features of hour h. The slope w is shared by the 24
hours and b is a per-hour offset, so there are 15 + 24 trainable numbers. With w = b = 0
the model is the 7-day mean baseline, and training moves away from it only if that lowers
the loss:
    loss="mse"   squared price error (predict-then-optimize, trained for accuracy)
    loss="spo"   SPO+ (spo.py): trained for the revenue of the schedule the LP makes of it
Training is full-batch Adam from a zero start, so it has no randomness.
"""
import numpy as np

from .features import local_features, scales


class LinearCorrector:
    def __init__(self, loss="spo", lossy=False, epochs=60, lr=0.01, l2=1e-3):
        self.loss, self.lossy, self.epochs, self.lr, self.l2 = loss, lossy, epochs, lr, l2

    def fit(self, X, prices):
        """X: raw inputs (N x RAW_DIM); prices: realized prices of the same days (N x 24)."""
        import torch
        F = local_features(X)
        n, _, f = F.shape
        flat = F.reshape(-1, f)
        self.mu = flat.mean(0)
        self.sd = np.where(flat.std(0) > 1e-8, flat.std(0), 1.0)
        Z = torch.tensor((F - self.mu) / self.sd)
        base = torch.tensor(F[:, :, :7].mean(2))               # 7 lagged prices -> mean7 profile
        cen, sc = scales(X)
        cen_t, sc_t = torch.tensor(cen)[:, None], torch.tensor(sc)[:, None]
        target = torch.tensor((prices - cen[:, None]) / sc[:, None])
        W = torch.zeros(f, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(24, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        if self.loss == "spo":
            # the downstream problem is the deployed one: a one-day plan, starting empty
            # (a one-day plan sells everything it holds by the end of a day of positive prices)
            from .spo import LPOracle, spo_plus
            oracle, s0 = LPOracle(self.lossy), np.zeros(n)
        for ep in range(self.epochs):
            if self.loss == "spo" and ep % 10 == 0:
                # p*(c), refreshed every 10 epochs: on a day with tied prices the LP has
                # several optimal plans and the warm-started solver may return another one
                p_true = oracle.argmin(prices, s0)
            opt.zero_grad()
            pred = base + Z @ W + b
            reg = self.l2 * ((W ** 2).sum() + (b ** 2).sum())
            if self.loss == "mse":
                loss = ((pred - target) ** 2).mean() + reg
            else:                                           # dollars for the LP
                loss = spo_plus(pred * sc_t + cen_t, prices, p_true, s0, oracle, 1.0 / sc) + reg
            loss.backward()
            opt.step()
            sched.step()
        self.W, self.b = W.detach().numpy().copy(), b.detach().numpy().copy()
        return self

    def predict(self, X):
        """Price forecast in $/MWh, N x 24. Plain NumPy: torch is needed for training only."""
        return predict(self.__dict__, X)


def predict(c, X):
    """Forecast from stored weights c = {W, b, mu, sd} (also used by the run-time scheduler)."""
    X = np.atleast_2d(X)
    F = local_features(X)
    cen, sc = scales(X)
    out = F[:, :, :7].mean(2) + ((F - c["mu"]) / c["sd"]) @ c["W"] + c["b"]
    return out * sc[:, None] + cen[:, None]
