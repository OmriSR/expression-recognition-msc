"""FERModel: backbone + projection head for Face Expression Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn

from fer.config import ModelConfig
from fer.models.backbone_factory import create_backbone


class FERModel(nn.Module):
    """Face Expression Recognition model built on a timm backbone.

    Architecture::

        backbone
          -> AdaptiveAvgPool2d(1)  [only if backbone returns spatial features]
          -> Flatten
          -> Dropout(dropout)
          -> Linear(num_features, projection_dim)
          -> ReLU
          -> Dropout(dropout)
          -> Linear(projection_dim, num_classes)   [classifier head]

    When ``num_classes=0`` is passed to timm, most models already apply global
    average pooling and return a flat feature vector.  This class detects
    whether the backbone output is spatial (4-D) or already flat (2-D) and
    inserts an ``AdaptiveAvgPool2d`` + ``Flatten`` only when necessary.

    Args:
        backbone_name: A timm model identifier (e.g. ``"efficientnet_b0"``).
        num_classes: Number of output classes.
        pretrained: Load ImageNet pre-trained weights.
        projection_dim: Width of the intermediate projection layer.
        dropout: Dropout probability applied before each linear layer.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        num_classes: int = 3,
        pretrained: bool = True,
        projection_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.projection_dim = projection_dim

        self.backbone, num_features = create_backbone(backbone_name, pretrained=pretrained)

        # Probe whether the backbone outputs spatial (H x W) or flat features.
        # We do a single forward pass with a tiny dummy tensor on CPU.
        self._backbone_is_spatial = self._check_spatial_output()

        if self._backbone_is_spatial:
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        else:
            self.pool = nn.Identity()  # type: ignore[assignment]

        self.projection = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(num_features, projection_dim),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(projection_dim, num_classes),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_spatial_output(self) -> bool:
        """Return True if the backbone emits 4-D (B, C, H, W) tensors."""
        import torch

        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)
            out = self.backbone(dummy)
        return out.dim() == 4

    # ------------------------------------------------------------------
    # Forward passes
    # ------------------------------------------------------------------

    def _extract(self, x: torch.Tensor) -> torch.Tensor:
        """Run backbone + pool and return flat features of shape (B, num_features)."""
        features = self.backbone(x)
        features = self.pool(features)  # type: ignore[operator]
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits of shape ``(B, num_classes)``.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Logits tensor of shape ``(B, num_classes)``.
        """
        features = self._extract(x)
        projected = self.projection(features)
        return self.classifier(projected)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the projection-space embeddings of shape ``(B, projection_dim)``.

        These are the activations *after* the projection MLP but *before* the
        final classification linear layer.  Useful for metric learning or
        visualisation.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Feature tensor of shape ``(B, projection_dim)``.
        """
        features = self._extract(x)
        return self.projection(features)

    # ------------------------------------------------------------------
    # Class-method constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: ModelConfig) -> "FERModel":
        """Construct a :class:`FERModel` from a :class:`~fer.config.ModelConfig`.

        Args:
            config: Populated model configuration dataclass.

        Returns:
            Initialised :class:`FERModel`.
        """
        return cls(
            backbone_name=config.backbone,
            num_classes=config.num_classes,
            pretrained=config.pretrained,
            projection_dim=config.projection_dim,
            dropout=config.dropout,
        )
