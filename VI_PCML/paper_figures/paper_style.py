"""Common style of the result figures: three colors (red, black, gray), visible grids, no titles."""
import matplotlib.pyplot as plt

RED, BLACK, GRAY = "#c00000", "#000000", "#8c8c8c"
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "figure_data"      # curves saved by the notebooks
FIG = ROOT / "figures"                       # figures of the paper
FIG.mkdir(exist_ok=True)


def save(fig, name, dpi=250):
    """Save a figure of the paper and display it when running inside a notebook."""
    path = FIG / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None and path.suffix == ".png":
            display(Image(filename=str(path), width=900))
    except Exception:
        pass
    print("saved", path)


def set_style(base=22):
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": base,
                         "axes.labelsize": base + 2, "xtick.labelsize": base, "ytick.labelsize": base,
                         "legend.fontsize": base - 3, "axes.grid": True, "grid.color": "0.78",
                         "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True})


def letter(ax, s, x=0.03, y=0.95, **kw):
    ax.text(x, y, f"({s})", transform=ax.transAxes, va="top", fontsize=plt.rcParams["font.size"] + 4,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85), zorder=10, **kw)
