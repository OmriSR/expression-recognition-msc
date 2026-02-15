"""Unit tests for FERModel."""

from __future__ import annotations

import pytest
import torch
from fer.config import ModelConfig
from fer.models.fer_model import FERModel

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def efficientnet_model() -> FERModel:
    """Instantiate an efficientnet_b0 FERModel once per module (no pretrained weights)."""
    return FERModel(
        backbone_name="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        projection_dim=128,
        dropout=0.3,
    )


@pytest.fixture
def dummy_batch() -> torch.Tensor:
    """Random image batch: (4, 3, 112, 112)."""
    torch.manual_seed(0)
    return torch.randn(4, 3, 112, 112)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFERModelForwardPass:
    def test_output_shape(self, efficientnet_model: FERModel, dummy_batch: torch.Tensor) -> None:
        """forward() should return logits of shape (B, num_classes)."""
        efficientnet_model.eval()
        with torch.no_grad():
            logits = efficientnet_model(dummy_batch)
        assert logits.shape == (4, 3), f"Expected (4, 3), got {logits.shape}"

    def test_output_is_float(
        self, efficientnet_model: FERModel, dummy_batch: torch.Tensor
    ) -> None:
        efficientnet_model.eval()
        with torch.no_grad():
            logits = efficientnet_model(dummy_batch)
        assert logits.dtype == torch.float32

    def test_no_nan_in_output(
        self, efficientnet_model: FERModel, dummy_batch: torch.Tensor
    ) -> None:
        efficientnet_model.eval()
        with torch.no_grad():
            logits = efficientnet_model(dummy_batch)
        assert not torch.isnan(logits).any(), "NaN values found in model output"


class TestGetFeatures:
    def test_features_shape(
        self, efficientnet_model: FERModel, dummy_batch: torch.Tensor
    ) -> None:
        """get_features() should return embeddings of shape (B, projection_dim)."""
        efficientnet_model.eval()
        with torch.no_grad():
            features = efficientnet_model.get_features(dummy_batch)
        assert features.shape == (4, 128), f"Expected (4, 128), got {features.shape}"

    def test_features_are_not_logits(
        self, efficientnet_model: FERModel, dummy_batch: torch.Tensor
    ) -> None:
        """get_features() and forward() should return different tensors."""
        efficientnet_model.eval()
        with torch.no_grad():
            features = efficientnet_model.get_features(dummy_batch)
            logits = efficientnet_model(dummy_batch)
        # They have different shapes so they must differ.
        assert features.shape != logits.shape


class TestFromConfig:
    def test_from_config_builds_model(self) -> None:
        """FERModel.from_config() should produce a correctly configured model."""
        cfg = ModelConfig(
            backbone="efficientnet_b0",
            pretrained=False,
            num_classes=3,
            projection_dim=128,
            dropout=0.3,
        )
        model = FERModel.from_config(cfg)
        assert isinstance(model, FERModel)
        assert model.num_classes == 3
        assert model.projection_dim == 128

    def test_from_config_forward(self) -> None:
        cfg = ModelConfig(
            backbone="efficientnet_b0",
            pretrained=False,
            num_classes=5,
            projection_dim=64,
            dropout=0.0,
        )
        model = FERModel.from_config(cfg)
        model.eval()
        x = torch.randn(2, 3, 112, 112)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (2, 5)

    def test_from_config_features(self) -> None:
        cfg = ModelConfig(
            backbone="efficientnet_b0",
            pretrained=False,
            num_classes=3,
            projection_dim=256,
            dropout=0.0,
        )
        model = FERModel.from_config(cfg)
        model.eval()
        x = torch.randn(2, 3, 112, 112)
        with torch.no_grad():
            feats = model.get_features(x)
        assert feats.shape == (2, 256)


class TestBackboneVariants:
    """Test that FERModel works with the officially supported backbones."""

    @pytest.mark.parametrize("backbone", ["efficientnet_b0"])
    def test_backbone_forward(self, backbone: str) -> None:
        model = FERModel(
            backbone_name=backbone,
            num_classes=3,
            pretrained=False,
        )
        model.eval()
        x = torch.randn(2, 3, 112, 112)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (2, 3), (
            f"Backbone {backbone!r} produced unexpected output shape {logits.shape}"
        )
