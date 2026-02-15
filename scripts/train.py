#!/usr/bin/env python
"""Training entry-point for the Face Expression Recognition model.

Example usage::

    python scripts/train.py --config configs/base.yaml
    python scripts/train.py --config configs/base.yaml configs/overrides/focal.yaml

The script:
1. Parses CLI arguments.
2. Loads and merges YAML configs via :func:`~fer.config.load_config`.
3. Sets up reproducibility seeds, device, datamodule, model, loss, optimiser,
   scheduler, and callbacks.
4. Runs :meth:`~fer.training.trainer.Trainer.fit`.
5. Saves final metrics to the experiment directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the project src/ directory is on the path when run as a script.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


from fer.config import FERConfig, load_config
from fer.models.fer_model import FERModel
from fer.models.losses import create_loss
from fer.training.callbacks import EarlyStopping, ModelCheckpoint
from fer.training.optimizer_factory import create_optimizer, create_scheduler
from fer.training.trainer import Trainer
from fer.utils.mps_utils import get_device
from fer.utils.reproducibility import seed_everything

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a FER model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        nargs="+",
        metavar="YAML",
        required=True,
        help="One or more YAML config files.  Later files override earlier ones.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory for checkpoints and metrics.  "
            "Defaults to experiments/<backbone>_<timestamp>."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------


def _resolve_output_dir(args: argparse.Namespace, cfg: FERConfig) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    import datetime

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{cfg.model.backbone}_{ts}"
    return Path("experiments") / name


def _build_datamodule(cfg: FERConfig):
    """Import RAFDBDataModule lazily to avoid hard dependency at import time."""
    try:
        from fer.data.datamodule import RAFDBDataModule  # type: ignore[import]

        dm = RAFDBDataModule(
            root_dir=cfg.data.root_dir,
            processed_dir=cfg.data.processed_dir,
            image_size=cfg.data.image_size,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.data.num_workers,
            augmentation=cfg.training.augmentation,
        )
        dm.setup()
        return dm
    except ImportError as exc:
        raise RuntimeError(
            "Could not import RAFDBDataModule from fer.data.datamodule. "
            "Make sure the datamodule is implemented."
        ) from exc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # 1. Load config.
    cfg: FERConfig = load_config(*args.config)

    # 2. Reproducibility.
    seed_everything(cfg.training.seed)

    # 3. Device.
    device = get_device(cfg.training.device)
    print(f"Using device: {device}")

    # 4. Output directory.
    output_dir = _resolve_output_dir(args, cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # 5. Data.
    dm = _build_datamodule(cfg)
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    # 6. Model.
    model = FERModel.from_config(cfg.model)
    print(
        f"Model: {cfg.model.backbone}  "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )

    # 7. Loss.
    loss_fn = create_loss(
        use_focal=cfg.training.use_focal_loss,
        focal_gamma=cfg.training.focal_gamma,
        label_smoothing=cfg.training.label_smoothing,
        num_classes=cfg.model.num_classes,
    )

    # 8. Optimizer + scheduler.
    optimizer = create_optimizer(
        model,
        name=cfg.training.optimizer,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = create_scheduler(
        optimizer,
        name=cfg.training.scheduler,
        epochs=cfg.training.epochs,
        warmup_epochs=cfg.training.warmup_epochs,
    )

    # 9. Callbacks.
    callbacks = [
        EarlyStopping(patience=cfg.training.early_stopping_patience, mode="min"),
        ModelCheckpoint(save_dir=output_dir / "checkpoints", mode="max", metric_name="val_acc"),
    ]

    # 10. Trainer.
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        callbacks=callbacks,
        num_epochs=cfg.training.epochs,
    )

    # 11. Train.
    history = trainer.fit()

    # 12. Save metrics.
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    # Print final summary.
    if history["val_acc"]:
        best_acc = max(history["val_acc"])
        best_epoch = history["val_acc"].index(best_acc) + 1
        print(f"Best val_acc: {best_acc:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
