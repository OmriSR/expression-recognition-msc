"""Plain PyTorch training loop with MPS support."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from fer.training.callbacks import EarlyStopping, ModelCheckpoint
from fer.utils.mps_utils import safe_to_device

try:
    from rich.console import Console
    from rich.live import Live
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskID,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    from rich.table import Table

    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Return top-1 accuracy (fraction correct) for a batch."""
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def _print_epoch(
    epoch: int,
    num_epochs: int,
    train_loss: float,
    val_loss: float,
    val_acc: float,
    lr: float,
) -> None:
    print(
        f"Epoch [{epoch:>{len(str(num_epochs))}d}/{num_epochs}] "
        f"train_loss={train_loss:.4f}  "
        f"val_loss={val_loss:.4f}  "
        f"val_acc={val_acc:.4f}  "
        f"lr={lr:.2e}"
    )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Plain PyTorch trainer with optional callbacks and MPS support.

    Args:
        model: The model to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizer: Configured optimizer.
        scheduler: Optional LR scheduler (stepped once per epoch).
        loss_fn: Loss module that accepts ``(logits, targets)`` and returns a
            scalar.
        device: The :class:`~torch.device` on which to run training.
        callbacks: A list of callback objects.  :class:`~fer.training.callbacks.EarlyStopping`
            and :class:`~fer.training.callbacks.ModelCheckpoint` instances are
            handled automatically; other objects are ignored.
        num_epochs: Maximum number of training epochs.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        loss_fn: nn.Module,
        device: torch.device,
        callbacks: list[Any] | None = None,
        num_epochs: int = 50,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn.to(device)
        self.device = device
        self.callbacks: list[Any] = callbacks or []
        self.num_epochs = num_epochs

        # Split callbacks by type for convenience.
        self._early_stopping: EarlyStopping | None = next(
            (c for c in self.callbacks if isinstance(c, EarlyStopping)), None
        )
        self._checkpointer: ModelCheckpoint | None = next(
            (c for c in self.callbacks if isinstance(c, ModelCheckpoint)), None
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return safe_to_device(tensor, self.device)

    # ------------------------------------------------------------------
    # Per-epoch methods
    # ------------------------------------------------------------------

    def train_one_epoch(
        self,
        progress: "Progress | None" = None,
        batch_task: "TaskID | None" = None,
    ) -> dict[str, float]:
        """Run one full pass over the training set.

        Returns:
            Dict with keys ``"loss"`` and ``"accuracy"``.
        """
        self.model.train()

        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for images, targets in self.train_loader:
            images = self._to_device(images)
            targets = self._to_device(targets)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.loss_fn(logits, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_acc += _accuracy(logits.detach(), targets.detach())
            num_batches += 1

            if progress is not None and batch_task is not None:
                progress.advance(batch_task)

        n = max(num_batches, 1)
        return {"loss": total_loss / n, "accuracy": total_acc / n}

    def validate(self) -> dict[str, float]:
        """Run one full pass over the validation set in eval mode.

        Returns:
            Dict with keys ``"loss"`` and ``"accuracy"``.
        """
        self.model.eval()

        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        with torch.no_grad():
            for images, targets in self.val_loader:
                images = self._to_device(images)
                targets = self._to_device(targets)

                logits = self.model(images)
                loss = self.loss_fn(logits, targets)

                total_loss += loss.item()
                total_acc += _accuracy(logits, targets)
                num_batches += 1

        n = max(num_batches, 1)
        return {"loss": total_loss / n, "accuracy": total_acc / n}

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit(self) -> dict[str, list[float]]:
        """Run the full training loop.

        For each epoch:
        1. :meth:`train_one_epoch`
        2. :meth:`validate`
        3. Step the LR scheduler (if provided)
        4. Run callbacks (:class:`~fer.training.callbacks.ModelCheckpoint`
           and :class:`~fer.training.callbacks.EarlyStopping`)
        5. Print epoch summary

        Returns:
            History dict with lists keyed by ``"train_loss"``,
            ``"train_acc"``, ``"val_loss"``, ``"val_acc"``.
        """
        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        if _HAS_RICH:
            return self._fit_rich(history)
        return self._fit_plain(history)

    def _fit_plain(self, history: dict[str, list[float]]) -> dict[str, list[float]]:
        for epoch in range(1, self.num_epochs + 1):
            train_metrics = self.train_one_epoch()
            val_metrics = self.validate()
            if self.scheduler is not None:
                self.scheduler.step()

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])

            if self._checkpointer is not None:
                ckpt = self._checkpointer.step(val_metrics["accuracy"], self.model, epoch)
                if ckpt is not None:
                    print(f"  Checkpoint saved -> {ckpt}")

            should_stop = False
            if self._early_stopping is not None:
                should_stop = self._early_stopping.step(val_metrics["loss"])

            _print_epoch(
                epoch=epoch,
                num_epochs=self.num_epochs,
                train_loss=train_metrics["loss"],
                val_loss=val_metrics["loss"],
                val_acc=val_metrics["accuracy"],
                lr=self._current_lr(),
            )

            if should_stop:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(patience={self._early_stopping.patience})."  # type: ignore[union-attr]
                )
                break

        return history

    def _fit_rich(self, history: dict[str, list[float]]) -> dict[str, list[float]]:
        console = Console()
        table = Table(title="Training History", show_header=True, header_style="bold cyan")
        table.add_column("Epoch", justify="right", style="dim", width=6)
        table.add_column("train_loss", justify="right")
        table.add_column("val_loss", justify="right")
        table.add_column("val_acc", justify="right")
        table.add_column("LR", justify="right")
        table.add_column("Status", justify="left")

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        )

        epoch_task = progress.add_task("Epochs", total=self.num_epochs)

        with Live(progress, console=console, refresh_per_second=10):
            for epoch in range(1, self.num_epochs + 1):
                progress.update(
                    epoch_task,
                    description=f"Epoch {epoch}/{self.num_epochs}",
                )

                batch_task = progress.add_task(
                    "  Batches", total=len(self.train_loader)
                )
                train_metrics = self.train_one_epoch(progress=progress, batch_task=batch_task)
                progress.remove_task(batch_task)

                val_metrics = self.validate()

                if self.scheduler is not None:
                    self.scheduler.step()

                history["train_loss"].append(train_metrics["loss"])
                history["train_acc"].append(train_metrics["accuracy"])
                history["val_loss"].append(val_metrics["loss"])
                history["val_acc"].append(val_metrics["accuracy"])

                is_best = False
                if self._checkpointer is not None:
                    ckpt = self._checkpointer.step(val_metrics["accuracy"], self.model, epoch)
                    if ckpt is not None:
                        is_best = True

                should_stop = False
                if self._early_stopping is not None:
                    should_stop = self._early_stopping.step(val_metrics["loss"])

                if should_stop:
                    status = "[bold red]ES[/bold red]"
                elif is_best:
                    status = "[bold green]✓ best[/bold green]"
                else:
                    status = "—"

                table.add_row(
                    str(epoch),
                    f"{train_metrics['loss']:.4f}",
                    f"{val_metrics['loss']:.4f}",
                    f"{val_metrics['accuracy']:.4f}",
                    f"{self._current_lr():.2e}",
                    status,
                )

                progress.advance(epoch_task)

                if should_stop:
                    break

        console.print(table)
        return history
