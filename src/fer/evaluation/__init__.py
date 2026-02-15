"""FER evaluation package.

Public API
----------
.. code-block:: python

    from fer.evaluation import compute_metrics, generate_report
    from fer.evaluation import plot_confusion_matrix, plot_roc_curves, plot_training_history
"""

from fer.evaluation.metrics import compute_metrics
from fer.evaluation.report import generate_report
from fer.evaluation.visualizer import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_training_history,
)

__all__ = [
    "compute_metrics",
    "generate_report",
    "plot_confusion_matrix",
    "plot_roc_curves",
    "plot_training_history",
]
