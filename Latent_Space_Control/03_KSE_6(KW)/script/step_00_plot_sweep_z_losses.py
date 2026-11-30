from __future__ import annotations

# --- Imports and project paths ---

import csv
import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MultipleLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "mylog" / "training_sweep_results.csv"
OUT_DIR = REPO_ROOT / "fig" / "SWEEP"
TEX_BIN = Path("/Library/TeX/texbin")


# --- Architectures, metrics, and plot style ---

PLOT_ARCHITECTURES = (
    "64,128,64",
    "128,192,128",
    "128,256,128",
    "128,192,192,128",
)

METRIC_LABELS = {
    "val_loss": r"$\mathcal{L}$",
    "val_loss_recon": r"$\mathcal{L}_{\mathrm{rec}}$",
    "val_loss_single": r"$\mathcal{L}_{\mathrm{ss}}$",
    "val_loss_multi": r"$\mathcal{L}_{\mathrm{ms}}$",
}

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Computer Modern Roman"],
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
    "axes.edgecolor": "0.2",
    "axes.linewidth": 0.8,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 12,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
}

# Each entry gives the color, marker, and line style for one architecture.
SERIES_STYLES = (
    ("#3B6EA5", "o", "-"),
    ("#2B2B2B", "s", "--"),
    ("#B24A3A", "^", "-."),
    ("#4F7D5B", "D", ":"),
)


# --- Load and group the sweep results ---


def load_sweep(csv_path: Path) -> dict[str, list[dict[str, str]]]:
    grouped = {architecture: [] for architecture in PLOT_ARCHITECTURES}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            architecture = row["n"]
            if architecture in grouped:
                grouped[architecture].append(row)

    # Keep the configured legend order and sort each curve by latent dimension.
    grouped = {
        architecture: sorted(rows, key=lambda row: int(row["n_z"]))
        for architecture, rows in grouped.items()
        if rows
    }
    if not grouped:
        raise ValueError(f"No rows for the selected architectures in {csv_path}")
    return grouped


# --- Plot one validation metric ---


def plot_validation_metric(
    ax: Axes,
    grouped_rows: dict[str, list[dict[str, str]]],
    metric_name: str,
    *,
    use_decade_limits: bool = False,
) -> None:
    all_z_values = []
    all_metric_values = []
    for index, (architecture, rows) in enumerate(grouped_rows.items()):
        z_values = np.asarray([int(row["n_z"]) for row in rows], dtype=np.int32)
        metric_values = np.asarray([float(row[metric_name]) for row in rows], dtype=np.float64)
        all_z_values.append(z_values)
        all_metric_values.append(metric_values)
        color, marker, linestyle = SERIES_STYLES[index % len(SERIES_STYLES)]

        ax.plot(
            z_values,
            metric_values,
            color=color,
            marker=marker,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linestyle=linestyle,
            linewidth=1.6,
            markersize=5.0,
            label=rf"$N_{{\mathrm{{enc}}}}=({architecture})$",
        )

    z_min = min(int(values.min()) for values in all_z_values)
    z_max = max(int(values.max()) for values in all_z_values)
    ax.set_xlim(z_min, z_max)
    ax.set_yscale("log")
    if use_decade_limits:
        # Extend the standalone plot to the decades surrounding the data.
        values = np.concatenate(all_metric_values)
        positive_values = values[np.isfinite(values) & (values > 0.0)]
        if positive_values.size == 0:
            raise ValueError(f"{metric_name} has no positive finite values")
        lower_decade = 10.0 ** np.floor(np.log10(positive_values.min()))
        upper_decade = 10.0 ** np.ceil(np.log10(positive_values.max()))
        ax.set_ylim(lower_decade, upper_decade)
    else:
        ax.margins(y=0.06)

    ax.set_xlabel(r"$n_z$", labelpad=8)
    ax.set_ylabel(METRIC_LABELS[metric_name], labelpad=8)

    ax.xaxis.set_major_locator(MultipleLocator(5.0))
    ax.xaxis.set_minor_locator(MultipleLocator(2.5))
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))

    ax.grid(True, which="major", color="0.86", linewidth=0.8, alpha=0.65)
    ax.grid(True, which="minor", color="0.93", linewidth=0.5, alpha=0.55)
    ax.tick_params(axis="both", which="major", length=5, width=0.8, color="0.25")
    ax.tick_params(axis="both", which="minor", length=3, width=0.6, color="0.35")
    for spine in ax.spines.values():
        spine.set_color("0.2")


# --- Validation figures ---


def plot_total_validation_loss(grouped_rows: dict[str, list[dict[str, str]]]) -> Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    plot_validation_metric(ax, grouped_rows, "val_loss", use_decade_limits=True)
    ax.legend(
        loc="best",
        frameon=False,
        ncol=1,
        handlelength=2.4,
        columnspacing=1.2,
    )
    fig.tight_layout(pad=1.0)
    return fig


def plot_validation_grid(grouped_rows: dict[str, list[dict[str, str]]]) -> Figure:
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 7.2), sharex=True)
    for ax, metric_name in zip(axes.flat, METRIC_LABELS):
        plot_validation_metric(ax, grouped_rows, metric_name)
    for ax in axes[0]:
        ax.set_xlabel("")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=False,
        ncol=3,
        handlelength=2.4,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91), pad=1.0)
    return fig


# --- Script entry point ---


def main() -> None:
    # Make MacTeX available when launched from an editor or a non-login shell.
    path = os.environ.get("PATH", "")
    if TEX_BIN.is_dir() and str(TEX_BIN) not in path.split(os.pathsep):
        os.environ["PATH"] = f"{TEX_BIN}{os.pathsep}{path}"

    grouped_rows = load_sweep(CSV_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = (
        (plot_total_validation_loss, "z_vs_val_loss.pdf"),
        (plot_validation_grid, "z_vs_val_losses.pdf"),
    )

    with mpl.rc_context(PLOT_STYLE):
        for plot, filename in outputs:
            fig = plot(grouped_rows)
            fig.savefig(OUT_DIR / filename, bbox_inches="tight", transparent=True)
            plt.close(fig)

    print("Done")


if __name__ == "__main__":
    main()
