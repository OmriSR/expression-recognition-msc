"""Evaluation metrics for Face Expression Recognition.

Wraps scikit-learn metrics into a single convenient ``compute_metrics``
function that returns a flat dict suitable for logging, reporting, and
comparison across experiments.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[list[str]] = None,
) -> dict:
    """Compute a standard set of classification metrics.

    Args:
        y_true: 1-D array of ground-truth integer class indices with shape
            ``(N,)``.
        y_pred: 1-D array of predicted integer class indices with shape
            ``(N,)``.
        y_prob: Optional 2-D array of predicted class probabilities with shape
            ``(N, C)`` where *C* is the number of classes.  Required for AUC
            metrics.  Probabilities must sum to 1 along axis 1 (i.e., the
            output of a softmax layer).
        class_names: Optional list of human-readable class names with length
            *C*.  Used as keys for per-class metrics.  If ``None``, keys are
            formatted as ``"class_0"``, ``"class_1"``, etc.

    Returns:
        A flat ``dict`` containing:

        - ``accuracy`` – overall fraction of correct predictions.
        - ``balanced_accuracy`` – macro-averaged per-class recall (UAR).
        - ``uar`` – alias for ``balanced_accuracy`` (Unweighted Average
          Recall), the standard metric reported in FER papers.
        - ``f1_macro`` – macro-averaged F1 score across all classes.
        - ``f1_per_class`` – ``dict`` mapping class name to its F1 score.
        - ``precision_macro`` – macro-averaged precision.
        - ``recall_macro`` – macro-averaged recall (equals ``uar`` /
          ``balanced_accuracy`` when all classes are represented).
        - ``auc_macro`` – (only if *y_prob* provided) macro-averaged
          one-vs-rest ROC AUC.
        - ``auc_per_class`` – (only if *y_prob* provided) ``dict`` mapping
          class name to its one-vs-rest AUC score.

    Raises:
        ValueError: If shapes of *y_true* and *y_pred* do not match, or if
            *y_prob* has an incompatible shape.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, "
            f"got {y_true.shape} and {y_pred.shape}."
        )

    n_classes = int(np.max(y_true)) + 1 if len(y_true) > 0 else 1
    if class_names is None:
        class_names = [f"class_{i}" for i in range(n_classes)]

    labels = list(range(len(class_names)))

    accuracy: float = float(accuracy_score(y_true, y_pred))
    balanced_acc: float = float(balanced_accuracy_score(y_true, y_pred))

    f1_macro: float = float(
        f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )
    f1_per_class_arr: np.ndarray = f1_score(
        y_true, y_pred, average=None, labels=labels, zero_division=0
    )
    f1_per_class: dict[str, float] = {
        name: float(score) for name, score in zip(class_names, f1_per_class_arr)
    }

    precision_macro: float = float(
        precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )
    recall_macro: float = float(
        recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )

    metrics: dict = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "uar": balanced_acc,  # Unweighted Average Recall – standard FER metric
        "f1_macro": f1_macro,
        "f1_per_class": f1_per_class,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        if y_prob.ndim != 2:
            raise ValueError(
                f"y_prob must be a 2-D array of shape (N, C), got shape {y_prob.shape}."
            )
        if y_prob.shape[0] != y_true.shape[0]:
            raise ValueError(
                f"y_prob must have the same number of rows as y_true "
                f"({y_true.shape[0]}), got {y_prob.shape[0]}."
            )

        try:
            n_classes = y_prob.shape[1]
            if n_classes == 2:
                # Binary case: use probability of positive class
                auc_macro = float(roc_auc_score(y_true, y_prob[:, 1]))
                auc_per_class_arr = np.array([auc_macro, auc_macro])
            else:
                auc_macro = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
                auc_per_class_arr = roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average=None
                )
            auc_per_class: dict[str, float] = {
                name: float(score)
                for name, score in zip(class_names, auc_per_class_arr)
            }
            metrics["auc_macro"] = auc_macro
            metrics["auc_per_class"] = auc_per_class
        except ValueError as exc:
            # roc_auc_score raises ValueError when only one class is present
            # in y_true (e.g. during early training with tiny batches).
            metrics["auc_macro"] = float("nan")
            metrics["auc_per_class"] = {name: float("nan") for name in class_names}
            metrics["auc_warning"] = str(exc)

    return metrics
