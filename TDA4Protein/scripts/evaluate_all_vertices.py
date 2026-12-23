#!/usr/bin/env python3
"""Evaluate a trained ensemble over all surface vertices of the test proteins.

For every test protein the script recomputes the descriptors directly from the
protein CSV with the test-time protocol (topological descriptors at 6.25% of the
surface vertices, nearest-center assignment, chemical descriptors everywhere),
averages the interface propensities over the ensemble members, and reports the
per-protein ROC AUC and average precision together with the preprocessing time.

Examples
--------
    python scripts/evaluate_all_vertices.py --results-dir results/weighted_all_chem_9a
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.config import TEST_TDA_FRACTION  # noqa: E402
from protein_tda.descriptors import DescriptorBuilder  # noqa: E402
from protein_tda.evaluation import (  # noqa: E402
    ensemble_scores,
    mean_roc_curve,
    protein_descriptors,
    protein_metrics,
    roc_points,
)
from protein_tda.io import read_json, read_protein_csv, read_split, write_json  # noqa: E402
from protein_tda.model import build_mlp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Output directory of scripts/train_nn.py.")
    parser.add_argument("--csv-dir", type=Path, default=Path("data/protein_csvs"))
    parser.add_argument("--test-list", type=Path, default=Path("data/splits/testing.txt"))
    parser.add_argument("--tda-fraction", type=float, default=TEST_TDA_FRACTION,
                        help="Fraction of surface vertices at which TDA descriptors are "
                             "computed (use 1.0 for exact per-vertex descriptors).")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def load_ensemble(results_dir: Path, input_dim: int, summary: dict):
    models = []
    for seed_dir in sorted(results_dir.glob("seed*")):
        checkpoint = seed_dir / "model_best_val.pt"
        if not checkpoint.exists():
            continue
        member = read_json(seed_dir / "summary.json")
        model = build_mlp(input_dim, hidden=tuple(member["hidden"]), act=member["act"],
                          dropout=member["dropout"], seed=member["seed"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model.eval()
        models.append(model)
    if not models:
        raise FileNotFoundError(f"No ensemble members found in {results_dir}")
    return models


def main() -> None:
    args = parse_args()
    summary = read_json(args.results_dir / "summary.json")
    builder = DescriptorBuilder.load(args.results_dir / "descriptor_builder.joblib")
    models = load_ensemble(args.results_dir, builder.input_dim, summary)
    print(f"{len(models)} ensemble members | descriptor dimension {builder.input_dim}")

    test_ids = read_split(args.test_list)
    if args.limit:
        test_ids = test_ids[: args.limit]

    rows, curves, single_curves = [], [], []
    for i, protein_id in enumerate(test_ids, start=1):
        csv_path = args.csv_dir / f"{protein_id}.csv"
        if not csv_path.exists():
            continue
        df = read_protein_csv(csv_path)
        x, labels, seconds = protein_descriptors(
            df, builder, summary["patch_radius"], tda_fraction=args.tda_fraction,
            protein_id=protein_id)
        scores = ensemble_scores(models, x)
        metrics = protein_metrics(scores, labels)
        single = protein_metrics(ensemble_scores(models[:1], x), labels)
        rows.append({"protein_id": protein_id, "auc": metrics["auc"], "ap": metrics["ap"],
                     "auc_single_model": single["auc"], "n_points": metrics["n_points"],
                     "preprocessing_s": seconds})
        if np.isfinite(metrics["auc"]):
            curves.append(roc_points(scores, labels))
        if i % 25 == 0 or i == len(test_ids):
            print(f"[{i}/{len(test_ids)}] {protein_id} AUC {metrics['auc']:.3f}", flush=True)

    out_csv = args.results_dir / "per_protein_test_auc.csv"
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    auc = np.array([r["auc"] for r in rows], dtype=float)
    auc_single = np.array([r["auc_single_model"] for r in rows], dtype=float)
    ap = np.array([r["ap"] for r in rows], dtype=float)
    seconds = np.array([r["preprocessing_s"] for r in rows], dtype=float)

    fpr, tpr = mean_roc_curve(curves)
    with (args.results_dir / "roc_curve_test.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fpr", "tpr"])
        writer.writerows(zip(fpr, tpr))

    evaluation = {
        "n_test_proteins": int(np.isfinite(auc).sum()),
        "tda_fraction": args.tda_fraction,
        "test_auc_mean_ensemble": float(np.nanmean(auc)),
        "test_auc_median_ensemble": float(np.nanmedian(auc)),
        "test_auc_mean_single_model": float(np.nanmean(auc_single)),
        "test_ap_mean_ensemble": float(np.nanmean(ap)),
        "preprocessing_s_per_protein_mean": float(np.mean(seconds)),
        "preprocessing_s_per_protein_median": float(np.median(seconds)),
    }
    write_json(args.results_dir / "evaluation.json", evaluation)
    print(f"test AUC (mean) {evaluation['test_auc_mean_ensemble']:.3f} | "
          f"median {evaluation['test_auc_median_ensemble']:.3f} | "
          f"{evaluation['preprocessing_s_per_protein_median']:.1f} s/protein")


if __name__ == "__main__":
    main()
