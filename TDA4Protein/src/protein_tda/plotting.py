"""Figure style and plotting helpers for the manuscript and SI figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: colors used for the descriptor sets throughout the manuscript figures
FEATURE_COLORS = {
    "unweighted": "0.45",
    "chemical": "#ff7f0e",
    "weighted_elec": "#9467bd",
    "weighted_hb": "#e377c2",
    "weighted_hphob": "#2ca02c",
    "weighted_all": "#1f77b4",
    "weighted_all_chem": "k",
}

FEATURE_LABELS = {
    "unweighted": r"Unweighted TDA-NN",
    "chemical": r"Chemical only (NN)",
    "weighted_elec": r"Weighted TDA-NN ($f_\mathrm{elec}$)",
    "weighted_hb": r"Weighted TDA-NN ($f_\mathrm{hb}$)",
    "weighted_hphob": r"Weighted TDA-NN ($f_\mathrm{hphob}$)",
    "weighted_all": r"Weighted TDA-NN (all)",
    "weighted_all_chem": r"Weighted TDA-NN (all) + chemical",
}


def use_manuscript_style(usetex: bool = True) -> bool:
    """Apply the figure style used in the manuscript.

    LaTeX text rendering is used when available.  If the LaTeX installation cannot
    render a test label (for example when ``cm-super`` or ``dvipng`` is missing), the
    style falls back to mathtext with a serif font and a warning; the figures then
    look slightly different but are produced.  Returns whether LaTeX is in use.
    """

    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "axes.titlesize": 24,
            "legend.fontsize": 16,
        }
    )
    if not usetex:
        plt.rcParams["text.usetex"] = False
        return False

    plt.rcParams["text.usetex"] = True
    # lmodern is used as a substitute when cm-super is not installed
    plt.rcParams["text.latex.preamble"] = r"\usepackage{lmodern}"
    try:  # cheap end-to-end check of the LaTeX pipeline
        import io

        fig = plt.figure(figsize=(1, 1))
        fig.text(0.1, 0.1, r"$\chi(\ell)$")
        fig.savefig(io.BytesIO(), format="png")
        plt.close(fig)
        return True
    except Exception as error:  # pragma: no cover - depends on the LaTeX installation
        plt.close("all")
        plt.rcParams["text.usetex"] = False
        print(f"warning: LaTeX text rendering is unavailable ({type(error).__name__}); "
              f"falling back to mathtext. Pass --no-usetex to silence this.")
        return False


def angstrom() -> str:
    """Angstrom symbol that renders both with and without LaTeX text rendering."""

    return r"\AA" if plt.rcParams["text.usetex"] else "\u00c5"


def save_figure(fig, out_dir: str | Path, name: str, dpi: int = 300) -> None:
    """Save a figure as PDF and PNG with tight bounding boxes."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def legend_below(fig, handles, labels, ncol: int = 2, y: float = 0.0) -> None:
    """Place a shared legend below the axes so that it never overlaps the data."""

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               frameon=True)


def plot_roc_panel(ax, curves: dict[str, tuple[np.ndarray, np.ndarray]],
                   aucs: dict[str, float], title: str | None = None) -> None:
    """Mean ROC curves of several descriptor sets on one axis."""

    for name, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, color=FEATURE_COLORS.get(name, None), lw=1.8,
                label=f"{FEATURE_LABELS.get(name, name)} ({aucs[name]:.2f})")
    ax.plot([0, 1], [0, 1], color="0.7", lw=1.0)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if title:
        ax.set_title(title)


def plot_auc_versus_cost(ax, cost: dict[str, float], auc: dict[str, float],
                         xlabel: str, baselines: dict[str, tuple[float, float]] | None = None,
                         markers: dict[str, str] | None = None) -> None:
    """Accuracy-versus-cost scatter with the geometric deep learning baselines."""

    for name in cost:
        ax.scatter(cost[name], auc[name], s=110, zorder=3,
                   marker=(markers or {}).get(name, "o"),
                   color=FEATURE_COLORS.get(name, "k"), edgecolor="k", linewidth=0.6)
    for name, (x, y) in (baselines or {}).items():
        ax.scatter(x, y, marker="*", s=420, color="#d62728", edgecolor="k",
                   linewidth=0.6, zorder=4)
        ax.annotate(name, (x, y), xytext=(0, -26), textcoords="offset points",
                    ha="center", fontsize=16)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test AUC (mean per-protein)")
    ax.grid(alpha=0.3)


def plot_pca_projection(ax, projection: np.ndarray, labels: np.ndarray) -> None:
    """Two-component PCA projection of interface and non-interface patches."""

    for value, color, name in ((0, "blue", "non-interface"), (1, "red", "interface")):
        mask = labels == value
        ax.scatter(projection[mask, 0], projection[mask, 1], s=38, c=color, alpha=0.5,
                   edgecolor="k", linewidth=0.3, label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
