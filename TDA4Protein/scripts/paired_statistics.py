#!/usr/bin/env python3
"""Paired comparisons of per-protein test AUC values between descriptor sets.

Reads the ``per_protein_test_auc.csv`` files written by
``scripts/evaluate_all_vertices.py`` and reports, for every requested pair, the mean
paired difference, a protein-level bootstrap 95% confidence interval, the two-sided
Wilcoxon signed-rank p-value, and the fraction of proteins on which the first model is
better (Table S4).

Examples
--------
    python scripts/paired_statistics.py \
        --reference results/weighted_all_chem_9a \
        --compare results/chemical_9a results/weighted_all_9a \
        --output results/paired_statistics_9a.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.statistics import paired_comparison  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--compare", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/paired_statistics.csv"))
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_auc(results_dir: Path) -> pd.Series:
    df = pd.read_csv(results_dir / "per_protein_test_auc.csv")
    return df.set_index("protein_id")["auc"]


def main() -> None:
    args = parse_args()
    reference = load_auc(args.reference)
    rows = []
    for other_dir in args.compare:
        other = load_auc(other_dir)
        common = reference.index.intersection(other.index)
        result = paired_comparison(reference.loc[common].to_numpy(),
                                   other.loc[common].to_numpy(),
                                   n_boot=args.n_boot, seed=args.seed)
        rows.append({"model": args.reference.name, "compared_with": other_dir.name, **result})
        print(f"{args.reference.name} vs {other_dir.name}: "
              f"delta {result['delta_auc']:+.4f} "
              f"[{result['ci95_low']:+.4f}, {result['ci95_high']:+.4f}], "
              f"p = {result['wilcoxon_p']:.2e}, "
              f"better on {100 * result['fraction_proteins_better']:.0f}% of proteins")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
