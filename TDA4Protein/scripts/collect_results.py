#!/usr/bin/env python3
"""Collect the per-descriptor-set results into the manuscript comparison table.

Reads ``summary.json``, ``evaluation.json``, and ``per_protein_test_auc.csv`` from
every results directory given and writes one CSV row per descriptor set with the
columns of Table 3 of the manuscript.

Examples
--------
    python scripts/collect_results.py --results-dirs results/*_9a results/*_12a \
        --output results/comparison_table.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.io import read_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/comparison_table.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for results_dir in args.results_dirs:
        summary_path = results_dir / "summary.json"
        if not summary_path.exists():
            print(f"skipping {results_dir} (no summary.json)")
            continue
        summary = read_json(summary_path)
        row = {
            "results_dir": results_dir.name,
            "feature_set": summary["feature_set"],
            "patch_radius": summary["patch_radius"],
            "config": summary["config"],
            "input_dim": summary["input_dim"],
            "trainable_parameters": summary["trainable_parameters"],
            "train_auc_mean": round(summary["train_auc_mean"], 4),
            "val_auc_mean": round(summary["val_auc_mean"], 4),
            "selected_epochs": "/".join(str(e) for e in summary["selected_epochs"]),
            "training_time_per_model_s": round(summary["training_time_per_model_s"], 1),
        }
        evaluation_path = results_dir / "evaluation.json"
        if evaluation_path.exists():
            evaluation = read_json(evaluation_path)
            row.update({
                "test_auc_mean": round(evaluation["test_auc_mean_ensemble"], 4),
                "test_auc_median": round(evaluation["test_auc_median_ensemble"], 4),
                "test_auc_mean_single_model": round(evaluation["test_auc_mean_single_model"], 4),
                "test_ap_mean": round(evaluation["test_ap_mean_ensemble"], 4),
                "preprocessing_s_per_protein": round(
                    evaluation["preprocessing_s_per_protein_median"], 2),
                "n_test_proteins": evaluation["n_test_proteins"],
            })
        rows.append(row)

    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(table.to_string(index=False))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
