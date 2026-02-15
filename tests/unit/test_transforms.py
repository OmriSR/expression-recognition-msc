"""Unit tests for fer.data.transforms."""

from __future__ import annotations

import pytest
import torch
from fer.data.transforms import get_eval_transforms, get_train_transforms
from PIL import Image


def _make_pil_image(size: int = 64) -> Image.Image:
    """Create a simple RGB PIL image for testing."""
    import numpy as np

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


class TestGetTrainTransforms:
    @pytest.mark.parametrize("augmentation", ["light", "medium", "heavy"])
    def test_returns_tensor_of_correct_shape(self, augmentation: str):
        """Output tensor must be (3, image_size, image_size) for all augmentation levels."""
        image_size = 112
        transform = get_train_transforms(image_size=image_size, augmentation=augmentation)
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (3, image_size, image_size)

    @pytest.mark.parametrize("image_size", [64, 112, 224])
    def test_respects_image_size_parameter(self, image_size: int):
        transform = get_train_transforms(image_size=image_size, augmentation="medium")
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.shape == (3, image_size, image_size)

    def test_output_is_float_tensor(self):
        transform = get_train_transforms()
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.dtype == torch.float32

    def test_invalid_augmentation_raises(self):
        with pytest.raises(ValueError, match="augmentation"):
            get_train_transforms(augmentation="extreme")

    @pytest.mark.parametrize("augmentation", ["light", "medium", "heavy"])
    def test_all_augmentation_levels_are_callable(self, augmentation: str):
        """All augmentation level strings must produce a callable transform."""
        transform = get_train_transforms(augmentation=augmentation)
        assert callable(transform)

    def test_light_augmentation_works(self):
        transform = get_train_transforms(image_size=112, augmentation="light")
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.shape == (3, 112, 112)

    def test_medium_augmentation_works(self):
        transform = get_train_transforms(image_size=112, augmentation="medium")
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.shape == (3, 112, 112)

    def test_heavy_augmentation_works(self):
        transform = get_train_transforms(image_size=112, augmentation="heavy")
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.shape == (3, 112, 112)


class TestGetEvalTransforms:
    def test_returns_tensor_of_correct_shape(self):
        image_size = 112
        transform = get_eval_transforms(image_size=image_size)
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (3, image_size, image_size)

    @pytest.mark.parametrize("image_size", [64, 112, 224])
    def test_respects_image_size_parameter(self, image_size: int):
        transform = get_eval_transforms(image_size=image_size)
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.shape == (3, image_size, image_size)

    def test_output_is_float_tensor(self):
        transform = get_eval_transforms()
        pil_img = _make_pil_image()
        result = transform(pil_img)
        assert result.dtype == torch.float32

    def test_deterministic_output(self):
        """Eval transform must produce identical output for the same input."""
        transform = get_eval_transforms()
        pil_img = _make_pil_image()
        out1 = transform(pil_img)
        out2 = transform(pil_img)
        assert torch.allclose(out1, out2)
