#!/usr/bin/env python3
"""Evaluate a trained FER checkpoint on a test split.

Usage
-----
Minimal (uses config defaults)::

    python scripts/evaluate.py --checkpoint experiments/runs/my_run/best.pt

With explicit config overrides::

    python scripts/evaluate.py \\
        --checkpoint experiments/runs/my_run/best.pt \\
        --config configs/base.yaml configs/model/efficientnet_b0.yaml \\
        --output-dir experiments/runs/eval/my_run

The script prints a summary table to the terminal (via rich) and writes
confusion matrix and ROC curve plots to *output-dir*.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Make the src package importable when running from the repo root.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from fer.config import load_config
from fer.data.label_map import CLASS_NAMES, EXCLUDED_LABELS, RAFDB_TO_BINARY
from fer.data.rafdb_dataset import RAFDBDataset
from fer.data.transforms import get_eval_transforms
from fer.evaluation.report import generate_report
from fer.models.backbone_factory import create_backbone

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a FER checkpoint and generate a report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        metavar="PATH",
        help="Path to a .pt checkpoint file produced by the trainer.",
    )
    parser.add_argument(
        "--config",
        nargs="+",
        default=["configs/base.yaml"],
        metavar="YAML",
        help="One or more YAML config paths (merged left-to-right).",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/runs/eval",
        type=Path,
        metavar="DIR",
        help="Directory where plots and metric files are saved.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size from config (useful for large GPU memory).",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="Dataset split to evaluate on.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Model construction helpers
# ---------------------------------------------------------------------------


class FERClassifier(torch.nn.Module):
    """Simple classification head on top of a timm backbone.

    Architecture mirrors the model described in decisions/006-model-architecture::

        backbone -> dropout -> linear(backbone_dim, projection_dim) -> relu
                 -> dropout -> linear(projection_dim, num_classes)
    """

    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        projection_dim: int = 128,
        dropout: float = 0.3,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone, num_features = create_backbone(backbone_name, pretrained=pretrained)
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(p=dropout),
            torch.nn.Linear(num_features, projection_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(p=dropout),
            torch.nn.Linear(projection_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = load_config(*[Path(p) for p in args.config])
    print(f"Loaded config: {args.config}")

    # ── Device ───────────────────────────────────────────────────────────
    if cfg.training.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(cfg.training.device)
    print(f"Using device: {device}")

    # ── Model ────────────────────────────────────────────────────────────
    print(f"Building model: {cfg.model.backbone} ({cfg.model.num_classes} classes)")
    model = FERClassifier(
        backbone_name=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        projection_dim=cfg.model.projection_dim,
        dropout=cfg.model.dropout,
        pretrained=False,  # Weights will be loaded from checkpoint.
    )

    # ── Checkpoint ───────────────────────────────────────────────────────
    checkpoint_path = args.checkpoint
    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Support both raw state_dict files and dicts with a 'model_state_dict' key.
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        print(f"  [WARN] Missing keys in checkpoint: {missing}", file=sys.stderr)
    if unexpected:
        print(f"  [WARN] Unexpected keys in checkpoint: {unexpected}", file=sys.stderr)
    print("  Checkpoint loaded successfully.")

    model.to(device)
    model.eval()

    # ── Dataset / DataLoader ─────────────────────────────────────────────
    print(f"Building {args.split} dataloader from: {cfg.data.root_dir}")

    # Build label map and exclusions from config or defaults.
    if cfg.data.label_map:
        label_map: dict[int, int] = {int(k): int(v) for k, v in cfg.data.label_map.items()}
    else:
        label_map = RAFDB_TO_BINARY

    if cfg.data.exclude_labels:
        exclude_labels: set[int] = set(cfg.data.exclude_labels)
    else:
        exclude_labels = EXCLUDED_LABELS

    transform = get_eval_transforms(image_size=cfg.data.image_size)

    dataset = RAFDBDataset(
        root_dir=Path(cfg.data.root_dir),
        split=args.split,
        label_map=label_map,
        exclude_labels=exclude_labels,
        transform=transform,
    )
    print(f"  {args.split} split: {len(dataset)} samples")

    batch_size = args.batch_size or cfg.training.batch_size
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type != "cpu"),
    )

    # ── Report ───────────────────────────────────────────────────────────
    class_names = CLASS_NAMES[: cfg.model.num_classes]
    output_dir = args.output_dir / checkpoint_path.stem
    print(f"\nGenerating report -> {output_dir}")

    metrics = generate_report(
        model=model,
        dataloader=dataloader,
        device=device,
        class_names=class_names,
        output_dir=output_dir,
    )

    # ── Final summary ────────────────────────────────────────────────────
    print("\n=== Final Metrics Summary ===")
    print(f"  Accuracy          : {metrics['accuracy']:.4f}")
    print(f"  UAR               : {metrics['uar']:.4f}")
    print(f"  F1 Macro          : {metrics['f1_macro']:.4f}")
    if "auc_macro" in metrics:
        print(f"  AUC Macro (OvR)   : {metrics['auc_macro']:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
