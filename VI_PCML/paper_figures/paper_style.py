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


def _latex_works():
    """True if matplotlib can render text with LaTeX here (latex, dvipng/ghostscript and cm-super installed)."""
    import shutil
    if shutil.which("latex") is None:
        return False
    try:
        with plt.rc_context({"text.usetex": True}):
            fig = plt.figure()
            fig.text(0.5, 0.5, r"$\theta_P$ (a) 1.0")
            fig.canvas.draw()
            plt.close(fig)
        return True
    except Exception:
        plt.close("all")
        return False


USE_TEX = None


def set_style(base=22):
    """LaTeX text where it works; otherwise matplotlib's Computer Modern mathtext with the same sizes."""
    global USE_TEX
    if USE_TEX is None:
        USE_TEX = _latex_works()
    if not USE_TEX:
        plt.rcParams.update({"mathtext.fontset": "cm", "font.serif": ["cmr10", "DejaVu Serif"],
                             "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    plt.rcParams.update({"text.usetex": USE_TEX, "font.family": "serif", "font.size": base,
                         "axes.labelsize": base + 2, "xtick.labelsize": base, "ytick.labelsize": base,
                         "legend.fontsize": base - 3, "axes.grid": True, "grid.color": "0.78",
                         "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True})


def letter(ax, s, size=None):
    """Panel letter "(s)" outside the axes, above their top-left corner (as in Figures 1 and 2 of the paper).

    The letter is placed by layout(fig), which aligns it with the left edge of the axis labels."""
    t = ax.text(0.0, 1.0, f"({s})", transform=ax.transAxes, ha="left", va="bottom", clip_on=False,
                fontsize=size or plt.rcParams["font.size"] + 4)
    t._panel_letter = True
    return t


def layout(fig, gap=0.015, **kw):
    """tight_layout that also places the panel letters outside the axes (top left) and leaves room for them."""
    fig.tight_layout(**kw)
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            letters = [t for t in ax.texts if getattr(t, "_panel_letter", False)]
            if not letters:
                continue
            for t in letters:
                t.set_visible(False)
            yb = ax.yaxis.get_tightbbox(renderer)                   # y-axis label and the tick labels drawn
            x0 = min(ax.bbox.x0, yb.x0) if yb is not None else ax.bbox.x0
            y1 = max(ax.bbox.y1, yb.y1) if yb is not None else ax.bbox.y1
            y1 += gap * ax.bbox.height
            x_axes, y_axes = ax.transAxes.inverted().transform((x0, y1))
            for t in letters:
                t.set_position((x_axes, y_axes))
                t.set_visible(True)
        fig.tight_layout(**kw)
