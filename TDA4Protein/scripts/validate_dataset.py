#!/usr/bin/env python3
"""Check the split files against the available protein CSV files.

Writes a manifest with one row per protein (split, availability, number of surface
vertices, and interface fraction) so that the dataset used by a run is documented.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.io import CSV_COLUMNS, read_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", type=Path, default=Path("data/splits/training.txt"))
    parser.add_argument("--test-list", type=Path, default=Path("data/splits/testing.txt"))
    parser.add_argument("--csv-dir", type=Path, default=Path("data/protein_csvs"))
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset_split_manifest.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, missing = [], 0
    for split, path in (("train", args.train_list), ("test", args.test_list)):
        for protein_id in read_split(path):
            csv_path = args.csv_dir / f"{protein_id}.csv"
            if not csv_path.exists():
                missing += 1
                rows.append({"protein_id": protein_id, "split": split, "available": 0,
                             "n_vertices": "", "interface_fraction": "", "missing_columns": ""})
                continue
            df = pd.read_csv(csv_path)
            absent = [c for c in CSV_COLUMNS if c not in df.columns]
            rows.append({
                "protein_id": protein_id,
                "split": split,
                "available": int(not absent),
                "n_vertices": int(df.shape[0]),
                "interface_fraction": round(float(df["iface"].mean()), 4) if "iface" in df else "",
                "missing_columns": ";".join(absent),
            })

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n_train = sum(r["split"] == "train" for r in rows)
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"{n_train} training and {n_test} test entries; {missing} CSV files missing")
    print(f"Wrote manifest to: {args.manifest}")


if __name__ == "__main__":
    main()
