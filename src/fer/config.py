"""Pydantic configuration models with YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    dataset: str = "rafdb"
    root_dir: str = "data/raw/RAF-DB"
    processed_dir: str = "data/processed/rafdb_binary"
    image_size: int = 112
    num_workers: int = 4
    label_map: dict[str, int] = Field(default_factory=dict)
    exclude_labels: list[int] = Field(default_factory=list)
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1}
    )


class ModelConfig(BaseModel):
    backbone: str = "efficientnet_b0"
    pretrained: bool = True
    num_classes: int = 3
    projection_dim: int = 128
    dropout: float = 0.3


class TrainingConfig(BaseModel):
    batch_size: int = 32
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    early_stopping_patience: int = 10
    seed: int = 42
    device: str = "auto"
    augmentation: str = "medium"


class FERConfig(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return as dict."""
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(*yaml_paths: str | Path) -> FERConfig:
    """Load and merge multiple YAML configs into a FERConfig.

    Later files override earlier ones.
    """
    merged: dict[str, Any] = {}
    for path in yaml_paths:
        data = load_yaml(path)
        for key, value in data.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key].update(value)
            else:
                merged[key] = value
    return FERConfig(**merged)
