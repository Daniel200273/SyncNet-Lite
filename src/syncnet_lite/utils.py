"""Small shared helpers."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def parameter_report(model: nn.Module) -> str:
    """Per-submodule parameter counts.

    Useful when balancing the two heads: if the face head holds a tenth of the
    parameters of the audio head, matching their loss weights is not the same as
    treating the tasks equally.
    """
    lines = []
    for name, module in model.named_children():
        lines.append(f"  {name:<20} {count_parameters(module):>12,}")
    lines.append(f"  {'TOTAL':<20} {count_parameters(model):>12,}")
    return "\n".join(lines)
