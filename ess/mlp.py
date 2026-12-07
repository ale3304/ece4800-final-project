# Price forecast: 7-day mean profile + net(z_h, hour of day) + b_h, one tanh hidden layer,
# trained with the SPO+ loss (spo.py); the forecast averages a few seeds.
import numpy as np

from .features import local_features, scales

WEIGHTS = ("W1", "b1", "w2", "b2", "b", "mu", "sd")
_ANGLE = np.arange(24) * 2 * np.pi / 24
_HARMONICS = np.stack([np.sin(_ANGLE), np.cos(_ANGLE), np.sin(2 * _ANGLE), np.cos(2 * _ANGLE)], axis=1)


# 7-day mean profile (n x 24) and net inputs (n x 24 x 19: 15 per-hour features + 4 hour harmonics)
def inputs(X):
    F = local_features(X)
    return F[:, :, :7].mean(2), np.concatenate([F, np.repeat(_HARMONICS[None], len(F), axis=0)], axis=2)


class MLP:
    def __init__(self, lossy, hidden, epochs, lr, wd, seeds):
        self.lossy, self.hidden, self.epochs, self.lr, self.wd, self.seeds = lossy, hidden, epochs, lr, wd, seeds

    def fit(self, X, prices):
        import torch
        from .spo import LPOracle, spo_plus
        base, I = inputs(X)
        n, _, f = I.shape
        flat = I.reshape(-1, f)
        self.mu = flat.mean(0)
        self.sd = np.where(flat.std(0) > 1e-8, flat.std(0), 1.0)
        Z = torch.tensor((I - self.mu) / self.sd)
        base = torch.tensor(base)
        cen, sc = scales(X)
        cen_t, sc_t = torch.tensor(cen)[:, None], torch.tensor(sc)[:, None]
        s0 = np.zeros(n)                                        # one-day plans that start empty
        nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Linear(f, self.hidden), torch.nn.Tanh(),
                                      torch.nn.Linear(self.hidden, 1)).double()
            # zero output layer: training starts at the 7-day mean
            torch.nn.init.zeros_(net[2].weight)
            torch.nn.init.zeros_(net[2].bias)
            b = torch.zeros(24, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam(list(net.parameters()) + [b], lr=self.lr, weight_decay=self.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
            oracle = LPOracle(self.lossy)
            for ep in range(self.epochs):
                if ep % 10 == 0:
                    # refreshed: with tied prices the LP has several optimal plans
                    p_true = oracle.argmin(prices, s0)
                opt.zero_grad()
                pred = base + net(Z).squeeze(2) + b
                loss = spo_plus(pred * sc_t + cen_t, prices, p_true, s0, oracle, 1.0 / sc)
                loss.backward()
                opt.step()
                sched.step()
            nets.append([a.detach().numpy().copy()
                         for a in (net[0].weight, net[0].bias, net[2].weight[0], net[2].bias[0], b)])
        # seeds stacked on axis 0
        self.W1, self.b1, self.w2, self.b2, self.b = [np.stack(a) for a in zip(*nets)]
        return self

    def predict(self, X):
        return predict(self.__dict__, X)


# forecast in $/MWh (N x 24) from stored weights c (keys WEIGHTS)
def predict(c, X):
    X = np.atleast_2d(X)
    base, I = inputs(X)
    cen, sc = scales(X)
    Z = (I - c["mu"]) / c["sd"]
    out = np.mean([np.tanh(Z @ W1.T + b1) @ w2 + b2 + b
                   for W1, b1, w2, b2, b in zip(c["W1"], c["b1"], c["w2"], c["b2"], c["b"])], axis=0)
    return (base + out) * sc[:, None] + cen[:, None]
