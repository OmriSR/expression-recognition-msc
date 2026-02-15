"""Unit tests for loss functions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from fer.models.losses import FocalLoss, create_loss

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_batch(batch_size: int = 8, num_classes: int = 3, seed: int = 0):
    """Return (logits, targets) for a random batch."""
    torch.manual_seed(seed)
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    return logits, targets


# ---------------------------------------------------------------------------
# create_loss
# ---------------------------------------------------------------------------


class TestCreateLoss:
    def test_default_returns_cross_entropy(self) -> None:
        """Default call should return a CrossEntropyLoss instance."""
        loss_fn = create_loss()
        assert isinstance(loss_fn, nn.CrossEntropyLoss)

    def test_label_smoothing_is_set(self) -> None:
        loss_fn = create_loss(label_smoothing=0.2)
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
        assert abs(loss_fn.label_smoothing - 0.2) < 1e-6

    def test_focal_loss_requested(self) -> None:
        loss_fn = create_loss(use_focal=True, focal_gamma=1.5)
        assert isinstance(loss_fn, FocalLoss)
        assert abs(loss_fn.gamma - 1.5) < 1e-6

    def test_class_weights_accepted(self) -> None:
        loss_fn = create_loss(class_weights=[1.0, 2.0, 1.5], num_classes=3)
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
        assert loss_fn.weight is not None
        assert loss_fn.weight.shape == (3,)

    def test_class_weights_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="class_weights must have length"):
            create_loss(class_weights=[1.0, 2.0], num_classes=3)

    def test_focal_with_class_weights(self) -> None:
        loss_fn = create_loss(use_focal=True, class_weights=[1.0, 2.0, 0.5], num_classes=3)
        assert isinstance(loss_fn, FocalLoss)
        weight_buf = loss_fn.weight  # type: ignore[attr-defined]
        assert weight_buf is not None
        assert weight_buf.shape == (3,)


# ---------------------------------------------------------------------------
# FocalLoss
# ---------------------------------------------------------------------------


class TestFocalLoss:
    def test_scalar_output(self) -> None:
        """FocalLoss forward should return a scalar."""
        loss_fn = FocalLoss(gamma=2.0)
        logits, targets = _random_batch()
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0, "Expected scalar loss"

    def test_non_negative(self) -> None:
        loss_fn = FocalLoss(gamma=2.0)
        logits, targets = _random_batch()
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0.0

    def test_gamma_zero_close_to_cross_entropy(self) -> None:
        """With gamma=0 and no weights, focal loss ≈ cross-entropy."""
        logits, targets = _random_batch(seed=1)
        focal = FocalLoss(gamma=0.0)(logits, targets)
        ce = nn.CrossEntropyLoss()(logits, targets)
        assert abs(focal.item() - ce.item()) < 1e-4, (
            f"Focal (gamma=0) {focal.item():.6f} != CE {ce.item():.6f}"
        )

    def test_higher_gamma_reduces_easy_examples(self) -> None:
        """Focal loss with higher gamma should be <= focal loss with lower gamma
        when examples are 'easy' (model is confident and correct)."""
        # Create very confident correct predictions.
        torch.manual_seed(42)
        logits = torch.zeros(4, 3)
        logits[:, 0] = 10.0  # strongly predict class 0
        targets = torch.zeros(4, dtype=torch.long)  # true class is 0

        loss_low = FocalLoss(gamma=0.5)(logits, targets)
        loss_high = FocalLoss(gamma=4.0)(logits, targets)
        # Easy examples should be down-weighted more with higher gamma.
        assert loss_high.item() <= loss_low.item()

    def test_with_class_weights(self) -> None:
        """FocalLoss should accept and apply class weights."""
        weight = torch.tensor([1.0, 2.0, 0.5])
        loss_fn = FocalLoss(gamma=2.0, weight=weight)
        logits, targets = _random_batch()
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0
        assert not torch.isnan(loss)

    def test_reduction_none(self) -> None:
        loss_fn = FocalLoss(gamma=2.0, reduction="none")
        logits, targets = _random_batch(batch_size=4)
        loss = loss_fn(logits, targets)
        assert loss.shape == (4,)

    def test_reduction_sum(self) -> None:
        loss_fn_sum = FocalLoss(gamma=2.0, reduction="sum")
        loss_fn_none = FocalLoss(gamma=2.0, reduction="none")
        logits, targets = _random_batch(batch_size=4)
        assert abs(
            loss_fn_sum(logits, targets).item()
            - loss_fn_none(logits, targets).sum().item()
        ) < 1e-5
