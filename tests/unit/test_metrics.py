"""Unit tests for fer.evaluation.metrics."""

from __future__ import annotations

import numpy as np
import pytest
from fer.evaluation.metrics import compute_metrics

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def perfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """y_true and y_pred that are identical (perfect classifier)."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    return y_true, y_pred


@pytest.fixture()
def imperfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """y_true and y_pred with known errors for deterministic metric checks."""
    # 10 samples, 3 classes.
    # Class 0: 4 samples, 3 correct (1 missed -> predicted as 1)
    # Class 1: 3 samples, 2 correct (1 missed -> predicted as 2)
    # Class 2: 3 samples, 3 correct
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    return y_true, y_pred


@pytest.fixture()
def imbalanced_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Heavily imbalanced dataset to test balanced_accuracy."""
    # Class 0: 90 samples, all correct.
    # Class 1: 10 samples, all correct.
    y_true = np.array([0] * 90 + [1] * 10)
    y_pred = np.array([0] * 90 + [1] * 10)
    return y_true, y_pred


@pytest.fixture()
def softmax_probs_3class() -> np.ndarray:
    """Dummy softmax probability matrix (10 x 3) matching imperfect_predictions."""
    rng = np.random.default_rng(seed=0)
    # Shape: (10, 3) – rows sum to ~1.
    raw = rng.dirichlet(alpha=[5.0, 1.0, 1.0], size=10)
    return raw.astype(np.float32)


# ---------------------------------------------------------------------------
# TestComputeMetricsReturnKeys
# ---------------------------------------------------------------------------


class TestComputeMetricsReturnKeys:
    """Verify that the returned dict always contains the required keys."""

    def test_required_keys_present_without_probs(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        required = {
            "accuracy",
            "balanced_accuracy",
            "uar",
            "f1_macro",
            "f1_per_class",
            "precision_macro",
            "recall_macro",
        }
        assert required.issubset(metrics.keys()), (
            f"Missing keys: {required - metrics.keys()}"
        )

    def test_auc_keys_present_when_probs_provided(
        self, imperfect_predictions, softmax_probs_3class
    ):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred, y_prob=softmax_probs_3class)
        assert "auc_macro" in metrics
        assert "auc_per_class" in metrics

    def test_auc_keys_absent_when_no_probs(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert "auc_macro" not in metrics
        assert "auc_per_class" not in metrics


# ---------------------------------------------------------------------------
# TestPerfectPredictions
# ---------------------------------------------------------------------------


class TestPerfectPredictions:
    """All metrics should be 1.0 for a perfect classifier."""

    def test_accuracy_is_one(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == pytest.approx(1.0)

    def test_balanced_accuracy_is_one(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["balanced_accuracy"] == pytest.approx(1.0)

    def test_uar_equals_balanced_accuracy(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["uar"] == pytest.approx(metrics["balanced_accuracy"])

    def test_f1_macro_is_one(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["f1_macro"] == pytest.approx(1.0)

    def test_precision_macro_is_one(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["precision_macro"] == pytest.approx(1.0)

    def test_recall_macro_is_one(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["recall_macro"] == pytest.approx(1.0)

    def test_f1_per_class_all_one(self, perfect_predictions):
        y_true, y_pred = perfect_predictions
        class_names = ["happy", "upset", "neutral"]
        metrics = compute_metrics(y_true, y_pred, class_names=class_names)
        for name in class_names:
            assert metrics["f1_per_class"][name] == pytest.approx(1.0), (
                f"Expected f1_per_class['{name}'] == 1.0"
            )


# ---------------------------------------------------------------------------
# TestKnownValues
# ---------------------------------------------------------------------------


class TestKnownValues:
    """Test metrics against hand-computed values for the imperfect fixture."""

    def test_accuracy_known_value(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        # 8 out of 10 correct (indices 3 and 6 are wrong).
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == pytest.approx(0.8, abs=1e-6)

    def test_f1_per_class_keys_match_class_names(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        class_names = ["happy", "upset", "neutral"]
        metrics = compute_metrics(y_true, y_pred, class_names=class_names)
        assert set(metrics["f1_per_class"].keys()) == set(class_names)

    def test_f1_per_class_default_keys(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        # Default keys should be class_0, class_1, class_2.
        assert set(metrics["f1_per_class"].keys()) == {"class_0", "class_1", "class_2"}

    def test_f1_per_class_values_in_range(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        for name, score in metrics["f1_per_class"].items():
            assert 0.0 <= score <= 1.0, f"f1_per_class['{name}'] = {score} out of [0, 1]"

    def test_uar_is_alias_for_balanced_accuracy(self, imperfect_predictions):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["uar"] == pytest.approx(metrics["balanced_accuracy"])


# ---------------------------------------------------------------------------
# TestImbalancedClasses
# ---------------------------------------------------------------------------


class TestImbalancedClasses:
    """balanced_accuracy must differ from raw accuracy on imbalanced data."""

    def test_balanced_accuracy_equals_accuracy_for_perfect_imbalanced(
        self, imbalanced_predictions
    ):
        # When predictions are perfect, balanced_accuracy == accuracy == 1.0.
        y_true, y_pred = imbalanced_predictions
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["balanced_accuracy"] == pytest.approx(1.0)

    def test_balanced_accuracy_differs_from_accuracy_on_all_majority_pred(self):
        # Predict class 0 (90%) for all samples.
        y_true = np.array([0] * 90 + [1] * 10)
        y_pred = np.array([0] * 100)

        metrics = compute_metrics(y_true, y_pred)

        # Raw accuracy = 90/100 = 0.9
        assert metrics["accuracy"] == pytest.approx(0.9, abs=1e-6)

        # balanced_accuracy = mean(recall_class0, recall_class1) = mean(1.0, 0.0) = 0.5
        assert metrics["balanced_accuracy"] == pytest.approx(0.5, abs=1e-6)

    def test_balanced_accuracy_penalises_minority_misclassification(self):
        # All majority correctly classified; minority all wrong.
        y_true = np.array([0] * 9 + [1] * 1)
        y_pred = np.array([0] * 9 + [0] * 1)  # minority sample predicted as 0

        metrics = compute_metrics(y_true, y_pred)
        # Accuracy = 9/10 = 0.9, balanced = (1.0 + 0.0) / 2 = 0.5
        assert metrics["accuracy"] == pytest.approx(0.9, abs=1e-6)
        assert metrics["balanced_accuracy"] == pytest.approx(0.5, abs=1e-6)
        assert metrics["uar"] == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# TestAUCComputation
# ---------------------------------------------------------------------------


class TestAUCComputation:
    """Test AUC computation with explicit probability arrays."""

    def test_auc_macro_perfect_classifier(self):
        # For a perfect binary classifier with one-hot probs, AUC should be 1.0.
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_prob  = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ], dtype=np.float32)
        metrics = compute_metrics(y_true, y_pred, y_prob=y_prob, class_names=["a", "b"])
        assert metrics["auc_macro"] == pytest.approx(1.0)

    def test_auc_per_class_length_matches_class_names(
        self, imperfect_predictions, softmax_probs_3class
    ):
        y_true, y_pred = imperfect_predictions
        class_names = ["happy", "upset", "neutral"]
        metrics = compute_metrics(
            y_true, y_pred, y_prob=softmax_probs_3class, class_names=class_names
        )
        assert set(metrics["auc_per_class"].keys()) == set(class_names)

    def test_auc_values_in_range(self, imperfect_predictions, softmax_probs_3class):
        y_true, y_pred = imperfect_predictions
        metrics = compute_metrics(y_true, y_pred, y_prob=softmax_probs_3class)
        assert 0.0 <= metrics["auc_macro"] <= 1.0
        for name, score in metrics["auc_per_class"].items():
            assert 0.0 <= score <= 1.0, f"auc_per_class['{name}'] = {score} out of [0, 1]"

    def test_auc_random_classifier_near_half(self):
        # A random classifier (uniform probs) should have AUC close to 0.5.
        rng = np.random.default_rng(seed=42)
        n = 300
        y_true = rng.integers(0, 2, size=n)
        y_pred = rng.integers(0, 2, size=n)
        y_prob  = np.column_stack([rng.random(n), rng.random(n)])
        y_prob /= y_prob.sum(axis=1, keepdims=True)

        metrics = compute_metrics(y_true, y_pred, y_prob=y_prob, class_names=["neg", "pos"])
        # AUC for a random classifier is ~ 0.5; allow generous tolerance.
        assert metrics["auc_macro"] == pytest.approx(0.5, abs=0.15)


# ---------------------------------------------------------------------------
# TestInputValidation
# ---------------------------------------------------------------------------


class TestInputValidation:
    """compute_metrics should raise ValueError for invalid inputs."""

    def test_shape_mismatch_raises(self):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 1])
        with pytest.raises(ValueError, match="same shape"):
            compute_metrics(y_true, y_pred)

    def test_1d_y_prob_raises(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_prob  = np.array([0.9, 0.8, 0.7, 0.6])  # 1-D, should be 2-D
        with pytest.raises(ValueError, match="2-D array"):
            compute_metrics(y_true, y_pred, y_prob=y_prob)

    def test_y_prob_row_mismatch_raises(self):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 1, 2])
        y_prob  = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])  # only 2 rows
        with pytest.raises(ValueError, match="same number of rows"):
            compute_metrics(y_true, y_pred, y_prob=y_prob)
