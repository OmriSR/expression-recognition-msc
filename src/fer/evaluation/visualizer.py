"""Visualization utilities for FER evaluation results.

All public functions return a :class:`matplotlib.figure.Figure` object and
optionally save it to disk.  The caller is responsible for closing figures
when they are no longer needed (``plt.close(fig)``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    save_path: Optional[str | Path] = None,
    normalize: bool = True,
    figsize: tuple[int, int] = (8, 6),
    cmap: str = "Blues",
) -> Figure:
    """Plot a (optionally normalised) confusion matrix as a heatmap.

    Args:
        y_true: 1-D array of ground-truth integer class indices.
        y_pred: 1-D array of predicted integer class indices.
        class_names: Human-readable label for each class, length C.
        save_path: If provided, the figure is saved to this path.  Parent
            directories are created automatically.  Supported formats are
            determined by matplotlib (PNG, PDF, SVG, …).
        normalize: If ``True`` (default), each row is divided by the true
            class count so the matrix shows recall per class.
        figsize: Width and height of the figure in inches.
        cmap: Matplotlib / seaborn colormap name.

    Returns:
        The :class:`~matplotlib.figure.Figure` containing the heatmap.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fmt = "d"
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        # Avoid division by zero for classes with no samples.
        cm = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)
        fmt = ".2f"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    title = "Confusion Matrix (Normalised)" if normalize else "Confusion Matrix"
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# ROC curves (one-vs-rest)
# ---------------------------------------------------------------------------


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    save_path: Optional[str | Path] = None,
    figsize: tuple[int, int] = (8, 6),
) -> Figure:
    """Plot one-vs-rest ROC curves for each class plus the macro-average.

    Args:
        y_true: 1-D array of ground-truth integer class indices, shape ``(N,)``.
        y_prob: 2-D array of predicted class probabilities, shape ``(N, C)``.
            Rows must sum to 1 (softmax output).
        class_names: Human-readable label for each class, length *C*.
        save_path: If provided, the figure is saved to this path.
        figsize: Width and height of the figure in inches.

    Returns:
        The :class:`~matplotlib.figure.Figure` containing the ROC curve plot.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_classes = len(class_names)

    # Binarise labels for OvR computation.
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fpr: dict[int | str, np.ndarray] = {}
    tpr: dict[int | str, np.ndarray] = {}
    roc_auc: dict[int | str, float] = {}

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Compute macro-average ROC curve by interpolating all OvR curves on a
    # common FPR grid.
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    # Colour palette: one colour per class + grey for macro.
    palette = sns.color_palette("husl", n_classes)

    fig, ax = plt.subplots(figsize=figsize)

    for i, name in enumerate(class_names):
        ax.plot(
            fpr[i],
            tpr[i],
            color=palette[i],
            lw=2,
            label=f"{name} (AUC = {roc_auc[i]:.3f})",
        )

    ax.plot(
        fpr["macro"],
        tpr["macro"],
        color="grey",
        lw=2,
        linestyle="--",
        label=f"Macro-average (AUC = {roc_auc['macro']:.3f})",
    )

    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle=":", label="Random chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Training history
# ---------------------------------------------------------------------------


def plot_training_history(
    history: dict,
    save_path: Optional[str | Path] = None,
    figsize: tuple[int, int] = (12, 5),
) -> Figure:
    """Plot loss and accuracy (or any scalar metric) curves from a training log.

    The *history* dict is expected to contain at minimum the key ``"train_loss"``
    and may also include any subset of: ``"val_loss"``, ``"train_acc"``,
    ``"val_acc"``.  Each value should be a list/array of per-epoch scalar values.

    Args:
        history: Dict with keys like ``"train_loss"``, ``"val_loss"``,
            ``"train_acc"``, ``"val_acc"``.  Any additional keys whose name
            contains ``"loss"`` are plotted on the left axis; keys containing
            ``"acc"`` (or ``"uar"``) are plotted on the right axis.
        save_path: If provided, the figure is saved to this path.
        figsize: Width and height of the figure in inches.

    Returns:
        The :class:`~matplotlib.figure.Figure` containing the training curves.
    """
    # Partition history keys into loss-like and accuracy-like.
    loss_keys = [k for k in history if "loss" in k.lower()]
    acc_keys = [k for k in history if any(t in k.lower() for t in ("acc", "uar", "f1"))]

    has_loss = bool(loss_keys)
    has_acc = bool(acc_keys)

    n_panels = int(has_loss) + int(has_acc)
    if n_panels == 0:
        raise ValueError(
            "history dict must contain at least one key with 'loss' or 'acc'/'uar'/'f1'."
        )

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    palette = sns.color_palette("tab10")

    def _plot_group(ax: plt.Axes, keys: list[str], ylabel: str, title: str) -> None:
        for idx, key in enumerate(keys):
            values = history[key]
            epochs = range(1, len(values) + 1)
            linestyle = "--" if key.startswith("val") else "-"
            ax.plot(
                epochs,
                values,
                label=key,
                color=palette[idx % len(palette)],
                linestyle=linestyle,
                lw=2,
                marker="o",
                markersize=3,
            )
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    panel = 0
    if has_loss:
        _plot_group(axes[panel], loss_keys, "Loss", "Training / Validation Loss")
        panel += 1
    if has_acc:
        _plot_group(
            axes[panel], acc_keys, "Score", "Training / Validation Accuracy / UAR"
        )

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
