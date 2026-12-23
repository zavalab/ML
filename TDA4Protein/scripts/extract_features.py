#!/usr/bin/env python3
"""Extract weighted/unweighted alpha-complex EC functions and chemical descriptors.

One compressed NPZ file is written per protein, holding the descriptors of the
selected patch centers.  Patches are uncapped: every surface vertex within the patch
radius of the center enters the topological construction.

Examples
--------
    python scripts/extract_features.py --patch-radius 9 \
        --feature-dir data/features/alpha_9a
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.config import (  # noqa: E402
    CHEM_RADII,
    EC_RESOLUTION,
    TEST_CENTERS_PER_CLASS,
    TRAIN_CENTERS_PER_CLASS,
)
from protein_tda.features import extract_protein_features, sample_centers  # noqa: E402
from protein_tda.io import read_protein_csv, read_split, save_npz  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-list", type=Path, default=Path("data/splits/training.txt"))
    parser.add_argument("--test-list", type=Path, default=Path("data/splits/testing.txt"))
    parser.add_argument("--csv-dir", type=Path, default=Path("data/protein_csvs"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/features/alpha_9a"))
    parser.add_argument("--patch-radius", type=float, default=9.0)
    parser.add_argument("--chemical-radii", type=float, nargs="+", default=list(CHEM_RADII))
    parser.add_argument("--ec-resolution", type=int, default=EC_RESOLUTION)
    parser.add_argument("--centers-per-class", type=int, default=None,
                        help="Patch centers sampled per class and protein "
                             "(default: 200 for 9 A and 100 for 12 A training proteins, "
                             "300 for test proteins). Use 0 for every surface vertex.")
    parser.add_argument("--no-weighted", action="store_true", help="Skip the weighted EC functions.")
    parser.add_argument("--no-unweighted", action="store_true", help="Skip the unweighted EC function.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Small-run limit for smoke tests.")
    parser.add_argument("--timing-csv", type=Path, default=None)
    return parser.parse_args()


def centers_per_class(args, is_test: bool) -> int | None:
    if args.centers_per_class is not None:
        return None if args.centers_per_class == 0 else args.centers_per_class
    if is_test:
        return TEST_CENTERS_PER_CLASS
    return TRAIN_CENTERS_PER_CLASS.get(float(args.patch_radius), 200)


def main() -> None:
    args = parse_args()
    train_ids = read_split(args.train_list) if args.train_list.exists() else []
    test_ids = read_split(args.test_list) if args.test_list.exists() else []
    tagged = [(pid, False) for pid in train_ids] + [(pid, True) for pid in test_ids]
    if args.limit:
        tagged = tagged[: args.limit]
    args.feature_dir.mkdir(parents=True, exist_ok=True)
    timing_csv = args.timing_csv or args.feature_dir / "extraction_timing.csv"

    rows = []
    for i, (protein_id, is_test) in enumerate(tagged, start=1):
        input_csv = args.csv_dir / f"{protein_id}.csv"
        output_npz = args.feature_dir / f"{protein_id}.npz"
        if args.skip_existing and output_npz.exists():
            rows.append({"protein_id": protein_id, "status": "skipped", "seconds": 0.0,
                         "n_centers": "", "n_vertices": ""})
            continue
        if not input_csv.exists():
            rows.append({"protein_id": protein_id, "status": "missing_csv", "seconds": 0.0,
                         "n_centers": "", "n_vertices": ""})
            continue

        df = read_protein_csv(input_csv)
        centers = sample_centers(protein_id, df["iface"].to_numpy(),
                                 centers_per_class(args, is_test))
        tic = time.time()
        features = extract_protein_features(
            df,
            patch_radius=args.patch_radius,
            centers=centers,
            chem_radii=tuple(args.chemical_radii),
            resolution=args.ec_resolution,
            with_weighted=not args.no_weighted,
            with_unweighted=not args.no_unweighted,
        )
        seconds = time.time() - tic
        save_npz(
            output_npz,
            centers=features.centers,
            coords=features.coords,
            labels=features.labels,
            ec_unweighted=features.ec_unweighted,
            ec_weighted=features.ec_weighted,
            chemical=features.chemical,
            patch_sizes=features.patch_sizes,
            filtration_grid=features.filtration_grid,
        )
        rows.append({"protein_id": protein_id, "status": "processed", "seconds": seconds,
                     "n_centers": int(features.labels.shape[0]), "n_vertices": int(df.shape[0])})
        if i % 25 == 0 or i == len(tagged):
            print(f"[{i}/{len(tagged)}] {protein_id} ({seconds:.1f} s)", flush=True)

    timing_csv.parent.mkdir(parents=True, exist_ok=True)
    with timing_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["protein_id", "status", "seconds",
                                                    "n_centers", "n_vertices"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote features to: {args.feature_dir}")
    print(f"Wrote timing log to: {timing_csv}")


if __name__ == "__main__":
    main()
