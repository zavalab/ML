#!/usr/bin/env python3
"""Train the interface-prediction network for one descriptor set.

The script (i) splits the training proteins into training and validation proteins at
the protein level, (ii) fits the standardizer and the PCA projection of the descriptor
set on the training patches only, (iii) selects the network configuration and the
training epoch on the mean per-protein validation AUC, and (iv) retrains the selected
configuration with every random seed of the ensemble.

Examples
--------
    python scripts/train_nn.py --feature-dir data/features/alpha_9a \
        --feature-set weighted_all_chem --output-dir results/weighted_all_chem_9a
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.config import (  # noqa: E402
    BATCH_SIZE,
    EPOCHS,
    NN_CONFIGS,
    PCA_VARIANCE_THRESHOLD,
    SEEDS,
    SPLIT_SEED,
    VAL_FRACTION,
)
from protein_tda.descriptors import DescriptorBuilder, available_feature_sets, load_blocks  # noqa: E402
from protein_tda.io import read_split, split_train_validation, write_json  # noqa: E402
from protein_tda.training import stack_split, train_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--feature-set", required=True, choices=list(available_feature_sets()))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, default=Path("data/splits/training.txt"))
    parser.add_argument("--patch-radius", type=float, default=9.0)
    parser.add_argument("--configs", nargs="+", default=list(NN_CONFIGS),
                        help="Configurations of the grid to evaluate (default: all).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--variance-threshold", type=float, default=PCA_VARIANCE_THRESHOLD)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- protein-level training / validation split -------------------------
    available = {p.stem for p in args.feature_dir.glob("*.npz")}
    train_all = [pid for pid in read_split(args.train_list) if pid in available]
    train_ids, val_ids = split_train_validation(train_all, args.val_fraction, args.split_seed)
    print(f"{len(train_ids)} training and {len(val_ids)} validation proteins")

    # ---- descriptor builder fitted on the training patches only ------------
    train_blocks = [blocks for _, blocks, _ in load_blocks(args.feature_dir, train_ids, args.patch_radius)]
    builder = DescriptorBuilder(args.feature_set, args.patch_radius,
                                variance_threshold=args.variance_threshold).fit(train_blocks)
    del train_blocks
    builder.save(args.output_dir / "descriptor_builder.joblib")
    print(f"descriptor dimension: {builder.input_dim} "
          f"(PCA components: {builder.n_components}, chemical: {builder.use_chemical})")

    x_tr, y_tr, g_tr = stack_split(builder, args.feature_dir, train_ids, args.patch_radius)
    x_va, y_va, g_va = stack_split(builder, args.feature_dir, val_ids, args.patch_radius)

    # ---- configuration selection on the validation proteins ----------------
    selection = []
    for name in args.configs:
        cfg = NN_CONFIGS[name]
        out = train_model(x_tr, y_tr, g_tr, x_va, y_va, g_va, epochs=args.epochs,
                          batch_size=args.batch_size, seed=args.seeds[0], **cfg)
        selection.append({"config": name, **out["summary"]})
        print(f"  config {name}: val AUC {out['summary']['val_auc_mean']:.4f} "
              f"({out['summary']['trainable_parameters']} parameters)")
    with (args.output_dir / "config_selection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selection[0]))
        writer.writeheader()
        writer.writerows(selection)
    best = max(selection, key=lambda row: row["val_auc_mean"])
    print(f"selected configuration: {best['config']}")

    # ---- ensemble over random seeds ----------------------------------------
    cfg = NN_CONFIGS[best["config"]]
    members, total_time = [], 0.0
    for seed in args.seeds:
        tic = time.time()
        out = train_model(x_tr, y_tr, g_tr, x_va, y_va, g_va, epochs=args.epochs,
                          batch_size=args.batch_size, seed=seed,
                          output_dir=args.output_dir / f"seed{seed}", **cfg)
        total_time += time.time() - tic
        members.append(out["summary"])
        write_json(args.output_dir / f"seed{seed}" / "summary.json", out["summary"])

    summary = {
        "feature_set": args.feature_set,
        "patch_radius": args.patch_radius,
        "config": best["config"],
        **{k: cfg[k] if k != "hidden" else list(cfg["hidden"]) for k in cfg},
        "input_dim": builder.input_dim,
        "pca_components": builder.n_components,
        "trainable_parameters": members[0]["trainable_parameters"],
        "seeds": list(args.seeds),
        "selected_epochs": [m["selected_epoch"] for m in members],
        "train_auc_mean": float(np.mean([m["train_auc_mean"] for m in members])),
        "val_auc_mean": float(np.mean([m["val_auc_mean"] for m in members])),
        "training_time_total_s": float(total_time),
        "training_time_per_model_s": float(total_time / len(members)),
        "n_train_proteins": len(train_ids),
        "n_val_proteins": len(val_ids),
        "n_train_patches": int(x_tr.shape[0]),
    }
    write_json(args.output_dir / "summary.json", summary)
    print(f"train AUC {summary['train_auc_mean']:.3f} | val AUC {summary['val_auc_mean']:.3f} | "
          f"{summary['trainable_parameters']} parameters | "
          f"{summary['training_time_per_model_s']:.0f} s per model")


if __name__ == "__main__":
    main()
