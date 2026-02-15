"""Unit tests for optimizer and scheduler factories."""

from __future__ import annotations

import pytest
import torch.nn as nn
from fer.training.optimizer_factory import create_optimizer, create_scheduler
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import LRScheduler, SequentialLR

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_model() -> nn.Module:
    """A tiny linear model for optimizer/scheduler testing."""
    return nn.Linear(16, 3)


# ---------------------------------------------------------------------------
# create_optimizer
# ---------------------------------------------------------------------------


class TestCreateOptimizer:
    def test_adamw_default(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model)
        assert isinstance(opt, AdamW)

    def test_adamw_explicit(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model, name="adamw", lr=1e-4, weight_decay=1e-5)
        assert isinstance(opt, AdamW)
        assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-10

    def test_sgd(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model, name="sgd", lr=0.01)
        assert isinstance(opt, SGD)
        assert abs(opt.param_groups[0]["lr"] - 0.01) < 1e-10
        assert abs(opt.param_groups[0]["momentum"] - 0.9) < 1e-6

    def test_sgd_case_insensitive(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model, name="SGD")
        assert isinstance(opt, SGD)

    def test_unknown_optimizer_raises(self, tiny_model: nn.Module) -> None:
        with pytest.raises(ValueError, match="Unknown optimizer"):
            create_optimizer(tiny_model, name="rmsprop")

    def test_weight_decay_set(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model, name="adamw", weight_decay=0.05)
        assert abs(opt.param_groups[0]["weight_decay"] - 0.05) < 1e-10


# ---------------------------------------------------------------------------
# create_scheduler
# ---------------------------------------------------------------------------


class TestCreateScheduler:
    def test_cosine_returns_scheduler(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model)
        sched = create_scheduler(opt, name="cosine", epochs=50, warmup_epochs=5)
        assert sched is not None
        assert isinstance(sched, LRScheduler)

    def test_cosine_is_sequential(self, tiny_model: nn.Module) -> None:
        """Cosine + warmup should produce a SequentialLR."""
        opt = create_optimizer(tiny_model)
        sched = create_scheduler(opt, name="cosine", epochs=50, warmup_epochs=5)
        assert isinstance(sched, SequentialLR)

    def test_none_returns_none(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model)
        sched = create_scheduler(opt, name="none")
        assert sched is None

    def test_step_scheduler(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model)
        sched = create_scheduler(opt, name="step", epochs=30)
        assert sched is not None

    def test_unknown_scheduler_raises(self, tiny_model: nn.Module) -> None:
        opt = create_optimizer(tiny_model)
        with pytest.raises(ValueError, match="Unknown scheduler"):
            create_scheduler(opt, name="plateau")

    def test_cosine_lr_decreases_after_warmup(self, tiny_model: nn.Module) -> None:
        """After warmup the LR should eventually decrease."""
        opt = create_optimizer(tiny_model, lr=1e-3)
        sched = create_scheduler(opt, name="cosine", epochs=20, warmup_epochs=3)
        assert sched is not None

        lrs = []
        for _ in range(20):
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])

        # After warmup completes the LR should start going down.
        # Check that the last LR is lower than the peak LR.
        assert lrs[-1] < max(lrs), "Expected LR to decrease after warmup"

    def test_warmup_epochs_exceeds_total(self, tiny_model: nn.Module) -> None:
        """Should not raise even when warmup_epochs >= epochs."""
        opt = create_optimizer(tiny_model)
        sched = create_scheduler(opt, name="cosine", epochs=5, warmup_epochs=10)
        assert sched is not None
