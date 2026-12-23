"""Training of the interface-prediction network.

The protocol follows the manuscript: minibatches of patches drawn across training
proteins, AdamW with optional cosine learning-rate decay, binary cross-entropy on a
single sigmoid output, and selection of both the configuration and the training epoch
on the mean per-protein ROC AUC of the **validation** proteins.  The test proteins are
never used for any modeling choice.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .config import BATCH_SIZE, EPOCHS
from .model import build_mlp, count_parameters


def per_protein_auc(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """ROC AUC computed separately for every protein."""

    out = []
    for g in np.unique(groups):
        mask = groups == g
        if np.unique(labels[mask]).size < 2:
            continue
        out.append(roc_auc_score(labels[mask], scores[mask]))
    return np.asarray(out, dtype=float)


def predict(model: torch.nn.Module, x: np.ndarray, batch: int = 65536) -> np.ndarray:
    """Interface propensities of a descriptor matrix."""

    model.eval()
    out = np.empty(x.shape[0], dtype=np.float32)
    with torch.no_grad():
        for start in range(0, x.shape[0], batch):
            chunk = torch.as_tensor(x[start:start + batch], dtype=torch.float32)
            out[start:start + batch] = torch.sigmoid(model(chunk)[:, 0]).numpy()
    return out


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    g_val: np.ndarray,
    hidden=(64, 32, 16),
    act: str = "silu",
    dropout: float = 0.0,
    lr: float = 1e-3,
    wd: float = 1e-4,
    cosine: bool = True,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    output_dir: str | Path | None = None,
) -> dict:
    """Train one model and keep the checkpoint of the best validation epoch."""

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_mlp(x_train.shape[1], hidden=hidden, act=act, dropout=dropout, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * int(np.ceil(x_train.shape[0] / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps) if cosine else None
    criterion = torch.nn.BCEWithLogitsLoss()

    xt = torch.as_tensor(x_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train.astype(np.float32))

    history, best = [], {"val_auc": -np.inf, "epoch": 0, "state": None}
    tic = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(x_train.shape[0])
        losses = []
        for start in range(0, perm.shape[0], batch_size):
            idx = torch.from_numpy(perm[start:start + batch_size])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xt[idx])[:, 0], yt[idx])
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            losses.append(float(loss.detach()))
        val_auc = float(np.mean(per_protein_auc(predict(model, x_val), y_val, g_val)))
        train_auc = float(np.mean(per_protein_auc(predict(model, x_train), y_train, g_train)))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "train_auc_mean": train_auc, "val_auc_mean": val_auc})
        if val_auc > best["val_auc"]:
            best = {"val_auc": val_auc, "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()},
                    "train_auc": train_auc}

    model.load_state_dict(best["state"])
    summary = {
        "input_dim": int(x_train.shape[1]),
        "hidden": list(hidden),
        "act": act,
        "dropout": dropout,
        "lr": lr,
        "wd": wd,
        "cosine": bool(cosine),
        "epochs": int(epochs),
        "seed": int(seed),
        "selected_epoch": int(best["epoch"]),
        "trainable_parameters": count_parameters(model),
        "train_auc_mean": float(best["train_auc"]),
        "val_auc_mean": float(best["val_auc"]),
        "training_time_s": float(time.time() - tic),
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output_dir / "model_best_val.pt")
        with (output_dir / "training_history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return {"model": model, "summary": summary, "history": history}


def stack_split(builder, feature_dir, protein_ids, patch_radius):
    """Descriptor matrix, labels, and protein index of a split."""

    from .descriptors import load_blocks

    xs, ys, gs = [], [], []
    for i, (_, blocks, labels) in enumerate(load_blocks(feature_dir, protein_ids, patch_radius)):
        xs.append(builder.transform(blocks))
        ys.append(labels)
        gs.append(np.full(labels.shape[0], i, dtype=np.int32))
    return (np.concatenate(xs).astype(np.float32),
            np.concatenate(ys).astype(np.int64),
            np.concatenate(gs))
