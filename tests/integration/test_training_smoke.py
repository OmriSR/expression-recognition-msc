"""Smoke test: end-to-end training for 2 epochs on synthetic data."""

from __future__ import annotations

import torch
from fer.models.fer_model import FERModel
from fer.models.losses import create_loss
from fer.training.callbacks import EarlyStopping, ModelCheckpoint
from fer.training.optimizer_factory import create_optimizer, create_scheduler
from fer.training.trainer import Trainer
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_loaders(
    num_samples: int = 20,
    num_classes: int = 3,
    image_size: int = 64,
    batch_size: int = 8,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Create synthetic DataLoaders of random image tensors and labels."""
    torch.manual_seed(seed)
    images = torch.randn(num_samples, 3, image_size, image_size)
    labels = torch.randint(0, num_classes, (num_samples,))

    # 80 / 20 train / val split.
    n_train = int(num_samples * 0.8)
    train_ds = TensorDataset(images[:n_train], labels[:n_train])
    val_ds = TensorDataset(images[n_train:], labels[n_train:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSmokeTraining:
    """End-to-end training smoke tests."""

    def test_two_epochs_no_error(self, tmp_path) -> None:
        """Training for 2 epochs should complete without raising an exception."""
        device = torch.device("cpu")
        train_loader, val_loader = _make_synthetic_loaders(num_samples=20, batch_size=4)

        model = FERModel(
            backbone_name="efficientnet_b0",
            num_classes=3,
            pretrained=False,
            projection_dim=128,
            dropout=0.0,  # Disable dropout for determinism.
        )
        loss_fn = create_loss(label_smoothing=0.0)
        optimizer = create_optimizer(model, name="adamw", lr=1e-3)
        scheduler = create_scheduler(optimizer, name="cosine", epochs=2, warmup_epochs=1)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            device=device,
            callbacks=[],
            num_epochs=2,
        )
        history = trainer.fit()

        # Check history structure.
        assert "train_loss" in history
        assert "val_loss" in history
        assert "train_acc" in history
        assert "val_acc" in history
        assert len(history["train_loss"]) == 2
        assert len(history["val_loss"]) == 2

    def test_history_contains_finite_values(self, tmp_path) -> None:
        """All recorded metric values should be finite (no NaN/inf)."""
        device = torch.device("cpu")
        train_loader, val_loader = _make_synthetic_loaders(num_samples=20, batch_size=4)

        model = FERModel("efficientnet_b0", num_classes=3, pretrained=False, dropout=0.0)
        loss_fn = create_loss()
        optimizer = create_optimizer(model, name="adamw", lr=1e-3)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            loss_fn=loss_fn,
            device=device,
            callbacks=[],
            num_epochs=2,
        )
        history = trainer.fit()

        import math

        for key, values in history.items():
            for v in values:
                assert math.isfinite(v), f"history[{key!r}] contains non-finite value: {v}"

    def test_checkpoint_saved(self, tmp_path) -> None:
        """ModelCheckpoint callback should save at least one checkpoint."""
        device = torch.device("cpu")
        train_loader, val_loader = _make_synthetic_loaders(num_samples=20, batch_size=4)

        model = FERModel("efficientnet_b0", num_classes=3, pretrained=False, dropout=0.0)
        loss_fn = create_loss()
        optimizer = create_optimizer(model, name="adamw", lr=1e-3)

        ckpt_cb = ModelCheckpoint(save_dir=tmp_path / "ckpts", mode="max", metric_name="val_acc")

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            loss_fn=loss_fn,
            device=device,
            callbacks=[ckpt_cb],
            num_epochs=2,
        )
        trainer.fit()

        best_path = tmp_path / "ckpts" / "best.pt"
        assert best_path.exists(), "best.pt checkpoint was not saved"

    def test_early_stopping_callback_invoked(self, tmp_path) -> None:
        """EarlyStopping with patience=1 and a large min_delta should stop early."""
        device = torch.device("cpu")
        train_loader, val_loader = _make_synthetic_loaders(num_samples=20, batch_size=4)

        model = FERModel("efficientnet_b0", num_classes=3, pretrained=False, dropout=0.0)
        loss_fn = create_loss()
        optimizer = create_optimizer(model, name="adamw", lr=1e-3)
        # min_delta=100.0 ensures virtually no epoch is counted as an improvement,
        # so after patience+1 = 2 epochs the trainer will stop.
        early_stop = EarlyStopping(patience=1, mode="min", min_delta=100.0)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            loss_fn=loss_fn,
            device=device,
            callbacks=[early_stop],
            num_epochs=10,  # Would run 10 epochs but early stopping kicks in.
        )
        history = trainer.fit()

        # With min_delta=100.0 no epoch 2+ will be counted as an improvement,
        # so training stops at epoch 2 (patience=1 non-improvement epochs).
        assert len(history["train_loss"]) < 10, (
            "Expected early stopping to terminate training before 10 epochs"
        )

    def test_focal_loss_smoke(self, tmp_path) -> None:
        """Training with FocalLoss should also complete without errors."""
        device = torch.device("cpu")
        train_loader, val_loader = _make_synthetic_loaders(num_samples=20, batch_size=4)

        model = FERModel("efficientnet_b0", num_classes=3, pretrained=False, dropout=0.0)
        loss_fn = create_loss(use_focal=True, focal_gamma=2.0)
        optimizer = create_optimizer(model, name="sgd", lr=0.01)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            loss_fn=loss_fn,
            device=device,
            callbacks=[],
            num_epochs=2,
        )
        history = trainer.fit()
        assert len(history["train_loss"]) == 2
