"""Optimizer and learning-rate scheduler factories."""

from __future__ import annotations

import torch.nn as nn
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
    StepLR,
)


def create_optimizer(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Optimizer:
    """Create an optimizer for *model*'s parameters.

    Args:
        model: The :class:`~torch.nn.Module` whose parameters will be
            optimised.
        name: Optimiser name – ``"adamw"`` or ``"sgd"``.
        lr: Base learning rate.
        weight_decay: L2 regularisation coefficient.

    Returns:
        A configured :class:`~torch.optim.Optimizer`.

    Raises:
        ValueError: If *name* is not a supported optimiser.
    """
    name_lower = name.lower()
    params = model.parameters()

    if name_lower == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)

    if name_lower == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)

    if name_lower == "sgd":
        return SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

    raise ValueError(
        f"Unknown optimizer {name!r}. Supported: 'adamw', 'adam', 'sgd'."
    )


def create_scheduler(
    optimizer: Optimizer,
    name: str = "cosine",
    epochs: int = 50,
    warmup_epochs: int = 5,
) -> LRScheduler | None:
    """Create a learning-rate scheduler.

    Supported schedulers
    --------------------
    ``"cosine"``
        Cosine annealing with a linear warm-up phase.  The warm-up phase uses
        :class:`~torch.optim.lr_scheduler.LinearLR` (factor 0.1 → 1.0 over
        ``warmup_epochs`` steps) followed by
        :class:`~torch.optim.lr_scheduler.CosineAnnealingLR` for the
        remaining epochs.

    ``"step"``
        :class:`~torch.optim.lr_scheduler.StepLR` that drops the LR by 10x
        every 10 epochs (no warmup).

    ``"none"`` / ``None``
        Returns ``None`` – no scheduling.

    Args:
        optimizer: The optimizer to schedule.
        name: Scheduler name (case-insensitive).
        epochs: Total number of training epochs.
        warmup_epochs: Number of warmup epochs (used by ``"cosine"``).

    Returns:
        A configured :class:`~torch.optim.lr_scheduler.LRScheduler`, or
        ``None`` if scheduling is disabled.

    Raises:
        ValueError: If *name* is not a supported scheduler.
    """
    name_lower = name.lower() if name else "none"

    if name_lower in {"none", ""}:
        return None

    if name_lower == "cosine":
        # Guard against warmup_epochs >= epochs.
        warmup = min(warmup_epochs, max(epochs - 1, 1))
        cosine_epochs = max(epochs - warmup, 1)

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=1e-6,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup],
        )

    if name_lower == "step":
        return StepLR(optimizer, step_size=10, gamma=0.1)

    raise ValueError(
        f"Unknown scheduler {name!r}. Supported: 'cosine', 'step', 'none'."
    )
