"""End-to-end evaluation report generation.

This module ties together inference, metric computation, and visualization
into a single ``generate_report`` entry point that saves plots and prints a
summary table to the terminal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fer.evaluation.metrics import compute_metrics
from fer.evaluation.visualizer import plot_confusion_matrix, plot_roc_curves

try:
    from rich.console import Console
    from rich.table import Table

    _RICH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _RICH_AVAILABLE = False


def _run_inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run forward passes over the full *dataloader* and collect predictions.

    Args:
        model: A trained PyTorch model in *eval* mode.  It must return a
            ``(N, C)`` logit tensor (i.e. the raw output before softmax).
        dataloader: DataLoader that yields ``(images, labels)`` batches.
        device: The device to run inference on.

    Returns:
        A 3-tuple ``(y_true, y_pred, y_prob)`` where:

        - ``y_true`` – 1-D integer array of ground-truth class indices,
          shape ``(N,)``.
        - ``y_pred`` – 1-D integer array of argmax-predicted class indices,
          shape ``(N,)``.
        - ``y_prob`` – 2-D float32 array of softmax probabilities,
          shape ``(N, C)``.
    """
    model.eval()
    all_labels: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []

    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch
            images = images.to(device)
            logits: torch.Tensor = model(images)
            all_labels.append(labels.numpy())
            all_logits.append(logits.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    logits_all = np.concatenate(all_logits, axis=0)

    # Convert logits -> probabilities via softmax.
    exp_logits = np.exp(logits_all - logits_all.max(axis=1, keepdims=True))
    y_prob = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    y_pred = y_prob.argmax(axis=1)

    return y_true.astype(int), y_pred.astype(int), y_prob.astype(np.float32)


def _print_summary_table(metrics: dict, class_names: list[str]) -> None:
    """Print a formatted summary of *metrics* using rich (or plain text fallback).

    Args:
        metrics: Dict returned by :func:`~fer.evaluation.metrics.compute_metrics`.
        class_names: Human-readable class names used as row labels.
    """
    if _RICH_AVAILABLE:
        console = Console()

        # ── Overall metrics ────────────────────────────────────────────────
        overall = Table(title="Overall Metrics", show_header=True, header_style="bold cyan")
        overall.add_column("Metric", style="bold")
        overall.add_column("Value", justify="right")

        scalar_keys = [
            ("accuracy", "Accuracy"),
            ("uar", "UAR (Balanced Accuracy)"),
            ("f1_macro", "F1 Macro"),
            ("precision_macro", "Precision Macro"),
            ("recall_macro", "Recall Macro"),
            ("auc_macro", "AUC Macro (OvR)"),
        ]
        for key, label in scalar_keys:
            if key in metrics:
                value = metrics[key]
                if isinstance(value, float) and not np.isnan(value):
                    overall.add_row(label, f"{value:.4f}")
                elif isinstance(value, float):
                    overall.add_row(label, "N/A")

        console.print(overall)

        # ── Per-class metrics ──────────────────────────────────────────────
        per_class = Table(
            title="Per-Class Metrics", show_header=True, header_style="bold magenta"
        )
        per_class.add_column("Class", style="bold")
        per_class.add_column("F1", justify="right")
        if "auc_per_class" in metrics:
            per_class.add_column("AUC (OvR)", justify="right")

        for name in class_names:
            f1_val = metrics["f1_per_class"].get(name, float("nan"))
            row = [name, f"{f1_val:.4f}" if not np.isnan(f1_val) else "N/A"]
            if "auc_per_class" in metrics:
                auc_val = metrics["auc_per_class"].get(name, float("nan"))
                row.append(f"{auc_val:.4f}" if not np.isnan(auc_val) else "N/A")
            per_class.add_row(*row)

        console.print(per_class)

    else:
        # Plain-text fallback
        print("\n=== Overall Metrics ===")
        for key in ("accuracy", "uar", "f1_macro", "precision_macro", "recall_macro", "auc_macro"):
            if key in metrics:
                print(f"  {key:25s}: {metrics[key]:.4f}")
        print("\n=== Per-Class F1 ===")
        for name, score in metrics["f1_per_class"].items():
            print(f"  {name:20s}: {score:.4f}")
        if "auc_per_class" in metrics:
            print("\n=== Per-Class AUC (OvR) ===")
            for name, score in metrics["auc_per_class"].items():
                print(f"  {name:20s}: {score:.4f}")


def generate_report(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: list[str],
    output_dir: str | Path,
    save_confusion_matrix: bool = True,
    save_roc_curves: bool = True,
) -> dict:
    """Run full evaluation and produce a report with plots and metrics.

    This function:

    1. Runs inference over the entire *dataloader*.
    2. Computes classification metrics via
       :func:`~fer.evaluation.metrics.compute_metrics`.
    3. Saves a confusion matrix plot and ROC curve plot to *output_dir*.
    4. Prints a summary table to the terminal using ``rich``.

    Args:
        model: Trained PyTorch model.  Must accept ``(N, C, H, W)`` image
            tensors and return ``(N, num_classes)`` logit tensors.
        dataloader: DataLoader that yields ``(images, labels)`` batches.
            Labels must be integer class indices in ``[0, num_classes)``.
        device: The device (``cpu``, ``cuda``, ``mps``) used for inference.
        class_names: Human-readable names for each class, length *num_classes*.
        output_dir: Directory where plots are written.  Created automatically
            if it does not exist.
        save_confusion_matrix: Whether to save the confusion matrix plot.
        save_roc_curves: Whether to save the ROC curves plot.

    Returns:
        The metrics dict returned by
        :func:`~fer.evaluation.metrics.compute_metrics`.  Always contains at
        least ``accuracy``, ``uar``, ``f1_macro``, and ``f1_per_class``.
        Also includes ``auc_macro`` and ``auc_per_class`` when inference
        produces probability outputs (which it always does in this function).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Inference ─────────────────────────────────────────────────
    print(f"Running inference on {len(dataloader.dataset)} samples...")  # type: ignore[arg-type]
    y_true, y_pred, y_prob = _run_inference(model, dataloader, device)
    print(f"  Done. Predicted {len(y_pred)} samples.")

    # ── Step 2: Metrics ───────────────────────────────────────────────────
    metrics = compute_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
    )

    # ── Step 3: Plots ─────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend; safe in scripts/notebooks.
    import matplotlib.pyplot as plt

    if save_confusion_matrix:
        cm_path = output_dir / "confusion_matrix.png"
        fig_cm = plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            save_path=cm_path,
        )
        plt.close(fig_cm)
        print(f"  Confusion matrix saved -> {cm_path}")

    if save_roc_curves:
        roc_path = output_dir / "roc_curves.png"
        try:
            fig_roc = plot_roc_curves(
                y_true=y_true,
                y_prob=y_prob,
                class_names=class_names,
                save_path=roc_path,
            )
            plt.close(fig_roc)
            print(f"  ROC curves saved      -> {roc_path}")
        except ValueError as exc:
            print(f"  Warning: could not generate ROC curves: {exc}")

    # ── Step 4: Summary table ─────────────────────────────────────────────
    _print_summary_table(metrics, class_names)

    return metrics
