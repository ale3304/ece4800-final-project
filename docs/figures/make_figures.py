# Black-and-white figures for the forecasting notes: PDF next to this file, 300 dpi PNG in results/figures/.
#   .venv/bin/python docs/figures/make_figures.py
import logging
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PNG_DIR = os.path.join(ROOT, "results", "figures")
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

import validate as V
from ess.data import build_dataset, SL_PAST_PR

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": "cmr10",
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "k",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.frameon": False,
    "legend.handlelength": 2.6,
    "legend.columnspacing": 1.6,
    "legend.borderaxespad": 0.2,
    "lines.solid_capstyle": "round",
})


def write(fig, name, **kw):
    # white axes backgrounds on a white page would only add a zero-opacity state to the PDF
    for ax in fig.axes:
        ax.patch.set_visible(False)
    fig.savefig(os.path.join(HERE, name + ".pdf"), **kw)
    fig.savefig(os.path.join(PNG_DIR, name + ".png"), dpi=300, **kw)
    plt.close(fig)


# ------------------------------------------------- model diagrams (lengths in points)

BLACK, WHITE = "#000000", "#ffffff"
MARGIN = 4.0


def canvas(x0, y0, x1, y1):
    # a page with room to spare around the given box; trim() cuts it
    x0, y0, x1, y1 = x0 - 72, y0 - 72, x1 + 72, y1 + 72
    fig = plt.figure(figsize=((x1 - x0) / 72, (y1 - y0) / 72), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    return fig, ax


def trim(fig, ax, name, x0, y0, x1, y1):
    # cut the page to the ink box of the shapes and the labels, plus a small margin
    to_points = ax.transData.inverted()
    for text in ax.texts:
        box = text.get_window_extent(fig.canvas.get_renderer()).transformed(to_points)
        x0, y0, x1, y1 = min(x0, box.x0), min(y0, box.y0), max(x1, box.x1), max(y1, box.y1)
    x0, y0, x1, y1 = x0 - MARGIN, y0 - MARGIN, x1 + MARGIN, y1 + MARGIN
    fig.set_size_inches((x1 - x0) / 72, (y1 - y0) / 72)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    write(fig, name)


def lines(ax, segs, width, z=1):
    ax.add_collection(LineCollection(segs, colors=BLACK, linewidths=width,
                                     capstyle="round", joinstyle="round", zorder=z))


def circle(ax, xy, r, filled, width, z=3):
    ax.add_patch(Circle(xy, r, facecolor=BLACK if filled else WHITE,
                        edgecolor=BLACK, linewidth=width, zorder=z))


def label(ax, x, y, text, size, va):
    ax.text(x, y, text, ha="center", va=va, fontsize=size, color=BLACK)


NET_SIZES = (19, 16, 1)
NET_LABELS = ("19", "16", "1")
NET_X = (0.0, 150.0, 245.0)
NET_PITCH = 13.0
NET_R = 3.2
NET_RING = 0.8
NET_WIRE = 0.26
NET_FONT = 9.0


def nn_diagram():
    cols = [[(x, ((n - 1) / 2 - i) * NET_PITCH) for i in range(n)] for x, n in zip(NET_X, NET_SIZES)]
    edge = NET_R + NET_RING / 2
    half = (NET_SIZES[0] - 1) / 2 * NET_PITCH + edge
    fig, ax = canvas(NET_X[0], -half, NET_X[-1], half)
    lines(ax, [(a, b) for left, right in zip(cols, cols[1:]) for a in left for b in right], NET_WIRE)
    for col in cols:
        for p in col:
            circle(ax, p, NET_R, False, NET_RING)
    for x, text in zip(NET_X, NET_LABELS):
        label(ax, x, -half - 8, text, NET_FONT, "top")
    trim(fig, ax, "nn_diagram", NET_X[0] - edge, -half, NET_X[-1] + edge, half)


L = ()
# each tree as nested (left, right) pairs, with the walk one input takes through it
FOREST = (
    (((L, L), ((L, L), ((L, (L, L)), L))), "RRLRR"),
    (((L, L), (L, L)), "RL"),
    (((L, (L, L)), (L, L)), "LRL"),
    ((((L, L), (L, (L, L))), (L, L)), "LRRL"),
)
TREE_DX = 13.0
TREE_DY = 20.0
TREE_GAP = 30.0
MID_GAP = 60.0
TREE_R = 3.2
THIN = 0.6
THICK = 1.2
MORE_R = 1.6
MORE_DX = 10.0
MORE_Y = -30.0
SUM_R = 7.5
SUM_Y = -150.0
FOREST_FONT = 10.5


def tidy(t, path=""):
    # x of every node relative to the root, with the left and right outline per level
    if not t:
        return {path: 0.0}, [0.0], [0.0]
    xl, ll, rl = tidy(t[0], path + "L")
    xr, lr, rr = tidy(t[1], path + "R")
    h = (max(a - b for a, b in zip(rl, lr)) + 1) / 2
    xs = {path: 0.0}
    xs.update({k: v - h for k, v in xl.items()})
    xs.update({k: v + h for k, v in xr.items()})
    left, right = [0.0], [0.0]
    for i in range(max(len(ll), len(lr))):
        left.append(min(c[i] + d for c, d in ((ll, -h), (lr, h)) if i < len(c)))
        right.append(max(c[i] + d for c, d in ((rl, -h), (rr, h)) if i < len(c)))
    return xs, left, right


def forest_geometry():
    # node positions of every tree, keyed by the left/right walk from its root
    shapes = [tidy(tree)[0] for tree, _ in FOREST]
    lows = [min(xs.values()) for xs in shapes]
    widths = [(max(xs.values()) - lo) * TREE_DX for xs, lo in zip(shapes, lows)]
    lefts = [-MID_GAP / 2 - widths[1] - TREE_GAP - widths[0], -MID_GAP / 2 - widths[1],
             MID_GAP / 2, MID_GAP / 2 + widths[2] + TREE_GAP]
    out = []
    for xs, lo, left, (_, walk) in zip(shapes, lows, lefts, FOREST):
        at = {p: (left + (v - lo) * TREE_DX, -len(p) * TREE_DY) for p, v in xs.items()}
        out.append((at, [walk[:k] for k in range(len(walk) + 1)]))
    return out


def forest_diagram():
    trees = forest_geometry()
    edge = TREE_R + THIN / 2
    half = max(abs(x) for at, _ in trees for x, _ in at.values()) + edge
    bottom = SUM_Y - SUM_R - THICK / 2
    fig, ax = canvas(-half, bottom, half, edge)
    for at, walk in trees:
        lines(ax, [(at[p[:-1]], at[p]) for p in at if p and p not in walk], THIN)
        lines(ax, [[at[p] for p in walk] + [(0.0, SUM_Y)]], THICK, z=2)
        for p, xy in at.items():
            circle(ax, xy, TREE_R, p in walk, THIN)
    for k in (-1, 0, 1):
        circle(ax, (k * MORE_DX, MORE_Y), MORE_R, True, 0)
    circle(ax, (0.0, SUM_Y), SUM_R, False, THICK)
    label(ax, 0.0, edge + 8, "200 trees", FOREST_FONT, "bottom")
    label(ax, 0.0, bottom - 7, "average", FOREST_FONT, "top")
    trim(fig, ax, "forest_diagram", -half, bottom, half, edge)


# ------------------------------------------------- forecasts and revenue

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
HOURS = np.arange(1, 25)
STYLE = {
    "price": dict(color="k", lw=1.6, label="true price"),
    "net": dict(color="k", lw=1.0, ls=(0, (4, 2)), label="net pair"),
    "forest": dict(color="k", lw=1.2, ls=(0, (0.1, 2)), dash_capstyle="round", label="forest"),
    "blend": dict(color="k", lw=0.8, marker="o", ms=2.6, mfc="w", mec="k", mew=0.6, label="blend 0.7 / 0.3"),
    "mean7": dict(color="k", lw=0.8, ls=(0, (6, 1.5, 1, 1.5)), label="7-day mean of past prices"),
}

X, P = build_dataset()
F = V.walk_forward(X, P)
SERIES = {"price": P, "net": (F["mlp_lossless"] + F["mlp_lossy"]) / 2, "forest": F["forest"],
          "blend": V.blend(F), "mean7": X[:, SL_PAST_PR].reshape(len(X), 7, 24).mean(1)}


def row(month, day):
    return int(np.flatnonzero((X[:, 0] == month) & (X[:, 1] == day))[0])


def handle(key):
    return Line2D([], [], **STYLE[key])


def corner(ax, text):
    ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top")


def hour_axis(ax):
    ax.set_xlim(0.5, 24.5)
    ax.set_xticks([1, 6, 12, 18, 24])


def forecast_days():
    keys = ("price", "net", "forest", "blend")
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.5), sharex=True, layout="constrained")
    for ax, (month, day) in zip(axes.ravel(), [(4, 15), (6, 15), (8, 5), (9, 15), (10, 15), (12, 15)]):
        i = row(month, day)
        for k in keys:
            ax.plot(HOURS, SERIES[k][i], **STYLE[k])
        lo = min(SERIES[k][i].min() for k in keys)
        hi = max(SERIES[k][i].max() for k in keys)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.2 * (hi - lo))
        hour_axis(ax)
        corner(ax, f"{day} {MONTHS[month - 1]}")
    fig.supxlabel("hour", fontsize=8)
    fig.supylabel(r"price (\$/MWh)", fontsize=8)
    fig.legend(handles=[handle(k) for k in keys], ncol=4, loc="outside upper center")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.04)
    write(fig, "forecast_days", bbox_inches="tight", pad_inches=0.02)


# closed-loop walk-forward totals for forest weight 1 - w = 0, 0.1, ..., 1 (w is the net weight, as in Note 4)
def blend_weight():
    va = np.arange(V.FIRST_VAL_ROW, len(X))
    f = np.round(np.arange(11) * 0.1, 1)
    rev = np.array([[V.simulate(V.blend(F, {"mlp": 1 - x, "forest": x})[va], P[va], lossy).sum() / 1000
                     for x in f] for lossy in (False, True)])
    for x, a, b in zip(f, *rev):
        print(f"forest weight {x:.1f}: lossless {1000 * a:,.0f}, lossy {1000 * b:,.0f}")
    r = np.ptp(rev, axis=1).max()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.0), sharex=True, layout="constrained")
    for ax, y, text in zip(axes, rev, ("(a) lossless", "(b) lossy")):
        lo = y.min() - 0.1 * r
        ax.axvline(0.3, color="k", lw=0.5, zorder=1)
        ax.plot(f, y, color="k", lw=1.0, marker="o", ms=3.2, mew=0.6, zorder=2)
        ax.set_ylim(lo, lo + 1.35 * r)
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.text(0.32, lo + 0.04 * r, "deployed", ha="left", va="bottom")
        corner(ax, text)
    axes[0].set_xlim(-0.03, 1.03)
    axes[0].set_xticks(np.arange(6) * 0.2)
    axes[0].set_ylabel(r"revenue (thousand \$)")
    fig.supxlabel(r"forest weight $1-w$", fontsize=8)
    fig.get_layout_engine().set(w_pad=0.03, wspace=0.04)
    write(fig, "blend_weight", bbox_inches="tight", pad_inches=0.02)


def model_outputs(month=4, day=15):
    i = row(month, day)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), sharey=True, layout="constrained")
    for ax, key, text in zip(axes, ("net", "forest", "blend"), ("(a) net pair", "(b) forest", "(c) blend 0.7 / 0.3")):
        ax.plot(HOURS, SERIES["mean7"][i], **STYLE["mean7"])
        ax.plot(HOURS, SERIES["price"][i], **STYLE["price"])
        ax.plot(HOURS, SERIES[key][i], **STYLE[key])
        hour_axis(ax)
        corner(ax, text)
    keys = ("price", "mean7", "net", "forest", "blend")
    lo = min(SERIES[k][i].min() for k in keys)
    hi = max(SERIES[k][i].max() for k in keys)
    axes[0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.2 * (hi - lo))
    axes[0].yaxis.set_major_locator(MultipleLocator(25))
    axes[0].set_ylabel(r"price (\$/MWh)")
    fig.supxlabel("hour", fontsize=8)
    fig.legend(handles=[handle(k) for k in keys], ncol=5, loc="outside upper center")
    fig.get_layout_engine().set(w_pad=0.03, wspace=0.04)
    write(fig, "model_outputs", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    os.makedirs(PNG_DIR, exist_ok=True)
    nn_diagram()
    forest_diagram()
    forecast_days()
    blend_weight()
    model_outputs()
