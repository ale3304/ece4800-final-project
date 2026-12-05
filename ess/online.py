# Online refitting during an evaluation run. Each day's inputs are kept; the next day's input
# carries that day's realized prices, so every day seen becomes a training row. Every `every`
# new rows the models are refitted on the latest `window` days (training year + days seen),
# one step per call so no day runs long: linear pair, net (lossless), net (lossy), forest.
# A failed step keeps the model in use; a call that does not follow the last one (new run,
# skipped day, new process) restarts from the fitted artifacts.
import datetime
import time
import numpy as np

from .data import build_dataset, SL_PAST_PR
from .forest import Forest
from .linear import LinearCorrector
from .mlp import MLPCorrector

STEPS = ("linear", "mlp_lossless", "mlp_lossy", "forest")
SLOW_S = 20.0       # a step slower than this turns refitting off for the run


# (month, day, days_remaining) of a call; True if cur is the day after prev
def follows(prev, cur):
    nxt = set()
    for year in (2000, 2001):                       # either year length: 28 Feb -> 29 Feb or 1 Mar
        try:
            d = datetime.date(year, prev[0], prev[1]) + datetime.timedelta(days=1)
            nxt.add((d.month, d.day))
        except ValueError:
            pass
    return (cur[0], cur[1]) in nxt and cur[2] == prev[2] - 1


class OnlineRefit:
    # models: {"corr": [lossless, lossy], "mlp": [lossless, lossy], "forest": m} as runtime loads them
    def __init__(self, models, cfg, every, window, warn=print):
        self.start = {"corr": list(models["corr"]), "mlp": list(models["mlp"]), "forest": models["forest"]}
        self.cfg, self.every, self.window, self.warn = cfg, every, window, warn
        self.train = None                           # training rows (X, P), read at the first refit
        self.reset()

    def reset(self):
        self.models = {k: (list(v) if isinstance(v, list) else v) for k, v in self.start.items()}
        self.seen_x, self.seen_p = [], []
        self.last, self.pending, self.new, self.queue, self.on = None, None, 0, [], True

    # called once per day with today's raw input x; returns the models to forecast with
    def day(self, key, x):
        if self.last is not None and follows(self.last, key):
            self.seen_x.append(self.pending)
            self.seen_p.append(x[SL_PAST_PR].reshape(7, 24)[0])     # yesterday's realized prices
            self.new += 1
            if self.new >= self.every and not self.queue:
                self.queue, self.new = list(STEPS), 0
        elif self.last is not None:
            self.reset()
        self.last, self.pending = key, np.array(x, dtype=float)
        if self.queue and self.on:
            self._step(self.queue.pop(0))
        return self.models

    def _rows(self):
        if self.train is None:
            self.train = build_dataset()
        X = np.vstack([self.train[0]] + self.seen_x)
        P = np.vstack([self.train[1]] + self.seen_p)
        return X[-self.window:], P[-self.window:]

    def _step(self, what):
        t = time.time()
        try:
            X, P = self._rows()
            cfg = self.cfg
            if what == "linear":
                fits = [LinearCorrector(lossy=lossy, **cfg["linear"]).fit(X, P) for lossy in (False, True)]
                self.models["corr"] = [dict(W=c.W, b=c.b, mu=c.mu, sd=c.sd) for c in fits]
            elif what == "forest":
                self.models["forest"] = Forest(cfg["seed"], **cfg["forest"]).fit(X, P).m
            else:
                k = int(what == "mlp_lossy")
                c = MLPCorrector(lossy=bool(k), **cfg["mlp"]).fit(X, P)
                nets = (self.models["mlp"] + [None, None])[:2]
                nets[k] = {a: getattr(c, a) for a in ("W1", "b1", "w2", "b2", "b", "mu", "sd")}
                self.models["mlp"] = nets
        except Exception as ex:
            self.warn(f"refit of {what} failed ({type(ex).__name__}: {ex}); keeping the current model")
        if time.time() - t > SLOW_S:
            self.warn(f"refit of {what} took {time.time() - t:.0f} s; refitting off for this run")
            self.on = False
