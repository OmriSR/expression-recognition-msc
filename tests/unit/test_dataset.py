"""Unit tests for fer.data.rafdb_dataset.RAFDBDataset.

These tests use a small temporary directory that mimics the RAF-DB structure
so that no real dataset is required.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from fer.data.label_map import EXCLUDED_LABELS, RAFDB_TO_BINARY
from fer.data.rafdb_dataset import RAFDBDataset
from fer.data.transforms import get_eval_transforms
from PIL import Image

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _create_fake_image(path: Path, size: int = 48) -> None:
    """Write a tiny random RGB JPEG to *path*."""
    rng = np.random.default_rng(abs(hash(path.name)) % (2**31))
    arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG")


@pytest.fixture()
def rafdb_root(tmp_path: Path) -> Path:
    """Create a minimal RAF-DB directory layout with 5 fake images.

    The images and labels chosen exercise:
    - Label 4 (Happiness -> 0 happy)       in train split
    - Label 7 (Neutral   -> 2 neutral)     in train split
    - Label 2 (Fear      -> 1 upset)       in train split
    - Label 1 (Surprise  -> excluded)      in train split
    - Label 5 (Sadness   -> 1 upset)       in test split
    """
    image_dir = tmp_path / "Image" / "aligned"
    image_dir.mkdir(parents=True)
    label_dir = tmp_path / "EmoLabel"
    label_dir.mkdir()

    # Create fake images.
    filenames_labels = [
        ("train_00001_aligned.jpg", 4),  # happy
        ("train_00002_aligned.jpg", 7),  # neutral
        ("train_00003_aligned.jpg", 2),  # upset (fear)
        ("train_00004_aligned.jpg", 1),  # surprise -> excluded
        ("test_0001_aligned.jpg",   5),  # upset (sadness)
    ]
    for filename, _ in filenames_labels:
        _create_fake_image(image_dir / filename)

    # Write label file.
    label_file = label_dir / "list_patition_lable.txt"
    label_file.write_text(
        "\n".join(f"{fn} {lbl}" for fn, lbl in filenames_labels) + "\n"
    )

    return tmp_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRAFDBDataset:
    def test_train_split_length_excludes_surprise(self, rafdb_root: Path):
        """Train split has 4 entries; 1 excluded (Surprise) -> 3 samples."""
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
        )
        assert len(ds) == 3

    def test_test_split_length(self, rafdb_root: Path):
        """Test split has 1 entry; none excluded -> 1 sample."""
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="test",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
        )
        assert len(ds) == 1

    def test_labels_are_remapped_correctly(self, rafdb_root: Path):
        """All returned labels must be new-class integers (not original RAF-DB labels)."""
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
        )
        # Collect all labels from the dataset.
        returned_labels = {ds.samples[i][1] for i in range(len(ds))}
        # We expect labels 0 (happy), 1 (upset), 2 (neutral) – no originals.
        assert returned_labels.issubset({0, 1, 2})
        # Specifically: 4->0, 7->2, 2->1
        expected = {0, 1, 2}
        assert returned_labels == expected

    def test_excluded_label_not_in_samples(self, rafdb_root: Path):
        """Surprise (original label 1) should be excluded, reducing sample count."""
        ds_no_exclude = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map={**RAFDB_TO_BINARY, 1: 0},  # map surprise instead of excluding
            exclude_labels=set(),
        )
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
        )
        assert len(ds) < len(ds_no_exclude), "Excluding surprise should reduce dataset size"

    def test_getitem_returns_tensor_and_int_without_transform(self, rafdb_root: Path):
        """__getitem__ returns (PIL.Image, int) when no transform is given."""
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
            transform=None,
        )
        img, lbl = ds[0]
        # Without a transform the image comes back as a PIL image.
        assert isinstance(lbl, int)

    def test_getitem_with_transform_returns_tensor(self, rafdb_root: Path):
        """__getitem__ returns a float tensor when a transform is applied."""
        transform = get_eval_transforms(image_size=112)
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
            transform=transform,
        )
        img, lbl = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 112, 112)
        assert isinstance(lbl, int)

    def test_invalid_split_raises_value_error(self, rafdb_root: Path):
        with pytest.raises(ValueError, match="split"):
            RAFDBDataset(
                root_dir=rafdb_root,
                split="validation",  # not a valid RAF-DB split name
                label_map=RAFDB_TO_BINARY,
                exclude_labels=EXCLUDED_LABELS,
            )

    def test_custom_exclude_set(self, rafdb_root: Path):
        """Passing an empty exclude set should include all labels present in the split."""
        # Without exclusions, all 4 train entries should be loaded.
        # Label 1 is in the data but not in RAFDB_TO_BINARY, so we provide a
        # custom label_map that includes it.
        custom_label_map = {**RAFDB_TO_BINARY, 1: 0}  # map surprise -> happy
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=custom_label_map,
            exclude_labels=set(),
        )
        assert len(ds) == 4

    def test_all_items_accessible(self, rafdb_root: Path):
        """Iterating over the full dataset must not raise exceptions."""
        transform = get_eval_transforms(image_size=64)
        ds = RAFDBDataset(
            root_dir=rafdb_root,
            split="train",
            label_map=RAFDB_TO_BINARY,
            exclude_labels=EXCLUDED_LABELS,
            transform=transform,
        )
        for i in range(len(ds)):
            img, lbl = ds[i]
            assert isinstance(img, torch.Tensor)
            assert isinstance(lbl, int)
