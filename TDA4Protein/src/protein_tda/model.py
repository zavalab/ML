"""Neural network model used for interface prediction."""

from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


def build_mlp(input_dim: int, hidden=(64, 32, 16), act: str = "silu",
              dropout: float = 0.0, seed: int = 0) -> nn.Sequential:
    """Feed-forward network with a single logit output.

    The grid of candidate configurations is restricted to at most 64 units per hidden
    layer so that the model size stays comparable to that of the geometric deep
    learning baselines (Table S1).
    """

    if act not in ACTIVATIONS:
        raise ValueError(f"act must be one of {sorted(ACTIVATIONS)}")
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    prev = int(input_dim)
    for width in hidden:
        layers.append(nn.Linear(prev, int(width)))
        layers.append(ACTIVATIONS[act]())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = int(width)
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""

    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
