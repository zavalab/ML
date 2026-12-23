#!/usr/bin/env python3
"""Generate the manuscript figures from the collected results.

Produces, for the descriptor sets whose results directories are given:

* ``roc_test_weighted``   mean test ROC curves per patch radius (Figure 7)
* ``auc_vs_cost``         test AUC versus preprocessing and training time (Figure 8)
* ``per_protein_auc_box`` distributions of per-protein test AUC (Figure S7)
* ``val_auc_training``    validation AUC during training (Figure S6)

The figures use the manuscript style (LaTeX text, serif font); pass ``--no-usetex``
on systems without a LaTeX installation.

Examples
--------
    python scripts/make_figures.py --results-dirs results/*_9a results/*_12a \
        --output-dir results/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402

from protein_tda.io import read_json  # noqa: E402
from protein_tda.plotting import (  # noqa: E402
    FEATURE_COLORS,
    angstrom,
    FEATURE_LABELS,
    legend_below,
    plot_auc_versus_cost,
    plot_roc_panel,
    save_figure,
    use_manuscript_style,
)

#: accuracy and cost of the geometric deep learning baselines (Table 3)
BASELINES = {
    "MaSIF-site": {"auc": 0.84, "preprocessing_s": 27.0, "training_s": 6 * 3600},
    "dMaSIF-site": {"auc": 0.868, "preprocessing_s": 0.35, "training_s": 6.3 * 3600},
}
MARKERS = {9.0: "o", 12.0: "s"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--no-usetex", action="store_true")
    return parser.parse_args()


def load_runs(results_dirs):
    runs = []
    for d in results_dirs:
        if not (d / "summary.json").exists():
            continue
        run = {"dir": d, "summary": read_json(d / "summary.json")}
        if (d / "evaluation.json").exists():
            run["evaluation"] = read_json(d / "evaluation.json")
        if (d / "roc_curve_test.csv").exists():
            run["roc"] = pd.read_csv(d / "roc_curve_test.csv")
        if (d / "per_protein_test_auc.csv").exists():
            run["per_protein"] = pd.read_csv(d / "per_protein_test_auc.csv")
        runs.append(run)
    return runs


def figure_roc(runs, out_dir):
    radii = sorted({r["summary"]["patch_radius"] for r in runs if "roc" in r})
    if not radii:
        return
    fig, axes = plt.subplots(1, len(radii), figsize=(6.5 * len(radii), 5.8))
    axes = np.atleast_1d(axes)
    for ax, radius in zip(axes, radii):
        curves, aucs = {}, {}
        for run in runs:
            if run["summary"]["patch_radius"] != radius or "roc" not in run:
                continue
            name = run["summary"]["feature_set"]
            curves[name] = (run["roc"]["fpr"].to_numpy(), run["roc"]["tpr"].to_numpy())
            aucs[name] = run["evaluation"]["test_auc_mean_ensemble"]
        plot_roc_panel(ax, curves, aucs)
        ax.set_title(f"({'ab'[list(radii).index(radius)]})")
    handles, labels = axes[0].get_legend_handles_labels()
    legend_below(fig, handles, labels, ncol=2)
    save_figure(fig, out_dir, "roc_test_weighted")


def figure_cost(runs, out_dir):
    runs = [r for r in runs if "evaluation" in r]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8))
    for ax, key, xlabel in (
        (axes[0], "preprocessing_s", "preprocessing time (s/protein)"),
        (axes[1], "training_s", "total training time (s)"),
    ):
        cost, auc, markers = {}, {}, {}
        for run in runs:
            name = run["summary"]["feature_set"]
            key_name = f"{name}@{run['summary']['patch_radius']:g}"
            cost[key_name] = (run["evaluation"]["preprocessing_s_per_protein_median"]
                              if key == "preprocessing_s"
                              else run["summary"]["training_time_per_model_s"])
            auc[key_name] = run["evaluation"]["test_auc_mean_ensemble"]
            markers[key_name] = MARKERS.get(run["summary"]["patch_radius"], "D")
            FEATURE_COLORS.setdefault(key_name, FEATURE_COLORS.get(name, "k"))
        plot_auc_versus_cost(
            ax, cost, auc, xlabel,
            baselines={k: (v[key], v["auc"]) for k, v in BASELINES.items()},
            markers=markers,
        )
    axes[0].set_title("(a)")
    axes[1].set_title("(b)")
    save_figure(fig, out_dir, "auc_vs_cost")


def figure_box(runs, out_dir):
    runs = [r for r in runs if "per_protein" in r]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(15.0, 6.5))
    data = [r["per_protein"]["auc"].dropna().to_numpy() for r in runs]
    labels = [f"{FEATURE_LABELS.get(r['summary']['feature_set'], r['summary']['feature_set'])}\n"
              f"({r['summary']['patch_radius']:g} {angstrom()})" for r in runs]
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=False,
                    meanprops=dict(marker="^", markerfacecolor="k", markeredgecolor="k"),
                    medianprops=dict(color="k", lw=2), showfliers=False)
    for patch, run in zip(bp["boxes"], runs):
        patch.set_facecolor(FEATURE_COLORS.get(run["summary"]["feature_set"], "0.7"))
        patch.set_alpha(0.75)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=12)
    ax.set_ylabel("per-protein test AUC")
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, out_dir, "per_protein_auc_box")


def figure_validation(runs, out_dir):
    histories = []
    for run in runs:
        files = sorted(run["dir"].glob("seed*/training_history.csv"))
        if files:
            histories.append((run, [pd.read_csv(f) for f in files]))
    if not histories:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    for run, dfs in histories:
        name = run["summary"]["feature_set"]
        curves = np.stack([df["val_auc_mean"].to_numpy() for df in dfs])
        epochs = dfs[0]["epoch"].to_numpy()
        ax.plot(epochs, curves.mean(axis=0), color=FEATURE_COLORS.get(name, "k"), lw=2,
                label=f"{FEATURE_LABELS.get(name, name)} ({run['summary']['patch_radius']:g} {angstrom()})")
        ax.fill_between(epochs, curves.min(axis=0), curves.max(axis=0),
                        color=FEATURE_COLORS.get(name, "k"), alpha=0.2, lw=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation AUC (mean per-protein)")
    handles, labels = ax.get_legend_handles_labels()
    legend_below(fig, handles, labels, ncol=2)
    save_figure(fig, out_dir, "val_auc_training")


def main() -> None:
    args = parse_args()
    use_manuscript_style(usetex=not args.no_usetex)
    runs = load_runs(args.results_dirs)
    if not runs:
        raise SystemExit("No results directories with summary.json were found.")
    figure_roc(runs, args.output_dir)
    figure_cost(runs, args.output_dir)
    figure_box(runs, args.output_dir)
    figure_validation(runs, args.output_dir)
    print(f"Wrote figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
