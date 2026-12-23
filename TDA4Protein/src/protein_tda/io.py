"""Input/output helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CSV_COLUMNS = ("x", "y", "z", "charge", "hbond", "hphob", "iface")


def read_split(path: str | Path) -> list[str]:
    """Read a protein-tag split file, ignoring blanks and comments."""

    lines = Path(path).read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def read_protein_csv(path: str | Path) -> pd.DataFrame:
    """Load a protein surface CSV and validate the required columns."""

    df = pd.read_csv(path)
    missing = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df.loc[:, list(CSV_COLUMNS)].copy()


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    """Save arrays as a compressed NPZ file, creating parent directories."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load an NPZ file into a plain dictionary."""

    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_json(path: str | Path, payload: dict) -> None:
    """Write a JSON file, creating parent directories."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def read_json(path: str | Path) -> dict:
    """Read a JSON file."""

    return json.loads(Path(path).read_text())


def split_train_validation(train_ids: list[str], val_fraction: float, seed: int):
    """Split the training proteins into training and validation proteins.

    The split is at the protein level: no patch of a validation protein is ever seen
    during training.
    """

    rng = np.random.default_rng(seed)
    ids = np.asarray(sorted(train_ids))
    perm = rng.permutation(len(ids))
    n_val = int(round(val_fraction * len(ids)))
    val = sorted(ids[perm[:n_val]].tolist())
    train = sorted(ids[perm[n_val:]].tolist())
    return train, val
