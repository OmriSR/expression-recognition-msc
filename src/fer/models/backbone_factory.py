"""Backbone factory for creating feature extractor models via timm."""

from __future__ import annotations

import timm
import torch.nn as nn

# Supported backbone names for reference.
SUPPORTED_BACKBONES: list[str] = [
    "efficientnet_b0",
    "resnet50",
    "mobilenetv3_large_100",
]


def create_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    """Create a backbone feature extractor using timm.

    The classifier head is removed (``num_classes=0``) so the model returns
    feature tensors directly.  The output dimensionality is inferred from the
    model's ``num_features`` attribute exposed by timm.

    Args:
        name: A timm model name, e.g. ``"efficientnet_b0"``, ``"resnet50"``,
            or ``"mobilenetv3_large_100"``.
        pretrained: Whether to load ImageNet pre-trained weights.

    Returns:
        A 2-tuple ``(backbone, num_features)`` where *backbone* is the
        :class:`~torch.nn.Module` and *num_features* is the integer output
        feature dimension produced by the backbone.

    Raises:
        ValueError: If *name* is not a valid timm model identifier.
    """
    try:
        backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
    except Exception as exc:
        raise ValueError(
            f"Could not create timm model {name!r}. "
            f"Check that the name is valid. Original error: {exc}"
        ) from exc

    # timm exposes num_features on all models with num_classes=0.
    num_features: int = backbone.num_features

    return backbone, num_features
