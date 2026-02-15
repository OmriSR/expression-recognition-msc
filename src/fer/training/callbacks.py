"""Training callbacks: early stopping and model checkpointing."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
import torch.nn as nn


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement after which training
            will be stopped.
        mode: ``"min"`` if a lower metric value is better (e.g. validation
            loss), ``"max"`` if a higher value is better (e.g. accuracy).
        min_delta: Minimum change in the monitored metric to qualify as an
            improvement.
    """

    def __init__(
        self,
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 0.0,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")

        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta

        self._best: float = float("inf") if mode == "min" else float("-inf")
        self._wait: int = 0
        self.stopped_epoch: int | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_improvement(self, value: float) -> bool:
        if self.mode == "min":
            return value < self._best - self.min_delta
        return value > self._best + self.min_delta

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self, metric_value: float) -> bool:
        """Update the callback with the latest metric value.

        Args:
            metric_value: The metric value at the end of the current epoch.

        Returns:
            ``True`` if training should stop, ``False`` otherwise.
        """
        if self._is_improvement(metric_value):
            self._best = metric_value
            self._wait = 0
        else:
            self._wait += 1

        if self._wait >= self.patience:
            return True
        return False

    @property
    def best(self) -> float:
        """The best metric value seen so far."""
        return self._best

    @property
    def wait(self) -> int:
        """Number of epochs since the last improvement."""
        return self._wait


class ModelCheckpoint:
    """Save the model whenever the monitored metric improves.

    Saved checkpoints are named ``checkpoint_epoch{epoch:03d}.pt``.  The
    best checkpoint is also copied to ``best.pt`` inside *save_dir*.

    Args:
        save_dir: Directory where checkpoints are written.  Created
            automatically if it does not exist.
        mode: ``"min"`` or ``"max"`` (see :class:`EarlyStopping`).
        metric_name: Human-readable name of the monitored metric, used in
            log messages.
    """

    def __init__(
        self,
        save_dir: str | Path,
        mode: str = "max",
        metric_name: str = "val_acc",
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")

        self.save_dir = Path(save_dir)
        self.mode = mode
        self.metric_name = metric_name

        self._best: float = float("inf") if mode == "min" else float("-inf")
        self.best_path: Path | None = None

        self.save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_improvement(self, value: float) -> bool:
        if self.mode == "min":
            return value < self._best
        return value > self._best

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(
        self,
        metric_value: float,
        model: nn.Module,
        epoch: int,
    ) -> Path | None:
        """Conditionally save *model* if *metric_value* is a new best.

        Args:
            metric_value: The monitored metric value at the end of *epoch*.
            model: The model whose ``state_dict`` will be saved.
            epoch: Current epoch index (0-based or 1-based – used for naming
                the checkpoint file only).

        Returns:
            The :class:`~pathlib.Path` to the saved checkpoint file if a new
            best was achieved, or ``None`` otherwise.
        """
        if not self._is_improvement(metric_value):
            return None

        self._best = metric_value
        ckpt_path = self.save_dir / f"checkpoint_epoch{epoch:03d}.pt"

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                self.metric_name: metric_value,
            },
            ckpt_path,
        )

        # Keep a canonical "best.pt" symlink / copy.
        best_path = self.save_dir / "best.pt"
        shutil.copy2(ckpt_path, best_path)
        self.best_path = best_path

        return ckpt_path

    @property
    def best(self) -> float:
        """The best metric value seen so far."""
        return self._best
