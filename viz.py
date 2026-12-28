"""Plot helpers shared by the notebooks, so each notebook can stay about ML."""
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

BLUE, ORANGE, AQUA, YELLOW = COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, GRAY, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#84b9f3", "#f7f7f7", "#f9b48f"])
TINTS = ListedColormap(["#cce3fd", "#fcd9c6", "#c2efe5"])

plt.rcParams.update({
    "figure.dpi": 90, "figure.facecolor": "white", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GRAY, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.prop_cycle": plt.cycler(color=COLORS),
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "xtick.color": GRAY, "ytick.color": GRAY, "lines.linewidth": 2, "legend.frameon": False,
})


def animate(fig, draw, frames, fps=5):
    """Call draw(i) for i in range(frames) and return a player with play/pause/step buttons."""
    movie = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    html = movie.to_jshtml(fps=fps, default_mode="once")
    plt.close(fig)
    return HTML(html)


def points(ax, X, y, names=None, size=32):
    """Scatter a 2-feature dataset. Class = colour AND marker shape."""
    for k in np.unique(y):
        ax.scatter(*X[y == k].T, s=size, color=COLORS[k], marker="os^D"[k], edgecolor="white",
                   linewidth=0.8, label=names[k] if names is not None else f"class {k}", zorder=3)


def regions(ax, predict, X, steps=120):
    """Shade the plane by what a model says there.

    predict maps an (n, 2) array to integer labels, or to floats meaning P(class 1).
    """
    pad = 0.08 * np.ptp(X, axis=0)
    (x0, y0), (x1, y1) = X.min(0) - pad, X.max(0) + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, steps), np.linspace(y0, y1, steps))
    z = np.asarray(predict(np.c_[gx.ravel(), gy.ravel()])).reshape(gx.shape)
    if np.issubdtype(z.dtype, np.integer):
        ax.pcolormesh(gx, gy, z, cmap=TINTS, vmin=0, vmax=2, shading="auto", rasterized=True)
    else:
        ax.contourf(gx, gy, z, levels=np.linspace(0, 1, 13), cmap=DIVERGING)
        if z.min() < 0.5 < z.max():
            ax.contour(gx, gy, z, levels=[0.5], colors=INK, linewidths=1.5)
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.grid(False)


def flow(*labels, highlight=()):
    """Draw a left-to-right box-and-arrow diagram."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(2.1 * n, 1.3))
    for i, label in enumerate(labels):
        on = i in highlight
        ax.text(i, 0, label, ha="center", va="center", color="white" if on else INK, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.55", fc=BLUE if on else "#eef5fe", ec=BLUE))
        if i:
            ax.annotate("", (i - 0.37, 0), (i - 0.63, 0),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.5))
    ax.set(xlim=(-0.5, n - 0.5), ylim=(-0.5, 0.5))
    ax.axis("off")
    plt.show()


def network(sizes, names):
    """Draw a fully connected network, one column of circles per layer."""
    fig, ax = plt.subplots(figsize=(2.2 * len(sizes), 3.4))
    ys = [np.arange(n) - (n - 1) / 2 for n in sizes]
    for i in range(len(sizes) - 1):
        for a in ys[i]:
            for b in ys[i + 1]:
                ax.plot([i, i + 1], [a, b], color="#c2c2c2", lw=0.8, zorder=1)
    for i, column in enumerate(ys):
        ax.scatter([i] * len(column), column, s=420, color=BLUE if 0 < i < len(sizes) - 1 else "#eef5fe",
                   edgecolor=BLUE, zorder=2)
        ax.text(i, max(sizes) / 2 + 0.35, names[i], ha="center", color=INK)
    ax.set(xlim=(-0.5, len(sizes) - 0.5), ylim=(-max(sizes) / 2 - 0.3, max(sizes) / 2 + 0.9))
    ax.axis("off")
    plt.show()
