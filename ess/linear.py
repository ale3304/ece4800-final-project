# Linear price forecast: 7-day mean profile + z_h^T w + b_h, with w shared by the 24 hours.
# loss "mse" trains for accuracy, "spo" for the revenue of the LP (spo.py).
import numpy as np

from .features import local_features, scales


class LinearCorrector:
    def __init__(self, loss="spo", lossy=False, epochs=60, lr=0.01, l2=1e-3):
        self.loss, self.lossy, self.epochs, self.lr, self.l2 = loss, lossy, epochs, lr, l2

    def fit(self, X, prices):
        import torch
        F = local_features(X)
        n, _, f = F.shape
        flat = F.reshape(-1, f)
        self.mu = flat.mean(0)
        self.sd = np.where(flat.std(0) > 1e-8, flat.std(0), 1.0)
        Z = torch.tensor((F - self.mu) / self.sd)
        base = torch.tensor(F[:, :, :7].mean(2))               # 7-day mean profile
        cen, sc = scales(X)
        cen_t, sc_t = torch.tensor(cen)[:, None], torch.tensor(sc)[:, None]
        target = torch.tensor((prices - cen[:, None]) / sc[:, None])
        W = torch.zeros(f, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(24, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        if self.loss == "spo":
            # trained through a one-day plan that starts empty
            from .spo import LPOracle, spo_plus
            oracle, s0 = LPOracle(self.lossy), np.zeros(n)
        for ep in range(self.epochs):
            if self.loss == "spo" and ep % 10 == 0:
                # p*(c), refreshed: with tied prices the LP has several optimal plans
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
        return predict(self.__dict__, X)


# forecast in $/MWh (N x 24) from stored weights c = {W, b, mu, sd}
def predict(c, X):
    X = np.atleast_2d(X)
    F = local_features(X)
    cen, sc = scales(X)
    out = F[:, :, :7].mean(2) + ((F - c["mu"]) / c["sd"]) @ c["W"] + c["b"]
    return out * sc[:, None] + cen[:, None]
