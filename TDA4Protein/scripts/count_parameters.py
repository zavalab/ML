#!/usr/bin/env python3
"""Count the trainable parameters of the candidate network configurations.

With ``--results-dir`` the parameter count of a trained model is reported; otherwise
the whole configuration grid is listed for a given descriptor dimension.  The grid is
capped at 64 units per hidden layer so that the models stay comparable in size to
MaSIF-site (9,267 trainable parameters) and dMaSIF-site (4,242).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_tda.config import NN_CONFIGS  # noqa: E402
from protein_tda.io import read_json  # noqa: E402
from protein_tda.model import build_mlp, count_parameters  # noqa: E402

REFERENCE = {"MaSIF-site": 9267, "dMaSIF-site": 4242}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dim", type=int, default=101,
                        help="Descriptor dimension (default: 101, the 9 A weighted TDA + chemical set).")
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.results_dir is not None:
        summary = read_json(args.results_dir / "summary.json")
        model = build_mlp(summary["input_dim"], hidden=tuple(summary["hidden"]),
                          act=summary["act"], dropout=summary["dropout"])
        print(f"{args.results_dir.name}: input dimension {summary['input_dim']}, "
              f"configuration {summary['config']}, {count_parameters(model):,} parameters")
        return

    print(f"descriptor dimension: {args.input_dim}")
    for name, cfg in NN_CONFIGS.items():
        model = build_mlp(args.input_dim, hidden=cfg["hidden"], act=cfg["act"],
                          dropout=cfg["dropout"])
        widths = "-".join(str(w) for w in cfg["hidden"])
        print(f"  ({name}) {widths:12s} {cfg['act']:5s} dropout {cfg['dropout']:<4} "
              f"-> {count_parameters(model):,} parameters")
    for name, value in REFERENCE.items():
        print(f"  reference: {name} {value:,} parameters")


if __name__ == "__main__":
    main()
