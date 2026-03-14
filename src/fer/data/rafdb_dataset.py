"""PyTorch Dataset for the RAF-DB facial expression database.

RAF-DB directory layout expected by this module::

    root_dir/
        Image/
            aligned/
                train_00001_aligned.jpg
                train_00002_aligned.jpg
                ...
                test_0001_aligned.jpg
                ...
        EmoLabel/
            list_patition_lable.txt   <- note: RAF-DB ships with this typo

The label file contains one entry per line::

    train_00001_aligned.jpg 4
    test_0001_aligned.jpg 7
    ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

# Name of the label file as shipped with RAF-DB (typo preserved).
_LABEL_FILE = "list_patition_label.txt"


class RAFDBDataset(Dataset):
    """RAF-DB dataset with label remapping and exclusion support.

    Args:
        root_dir: Root directory of the RAF-DB dataset.
        split: Dataset split to load, either ``"train"`` or ``"test"``.
        label_map: Mapping from original RAF-DB integer labels to new integer
            labels.  Labels absent from this mapping *and* not in
            *exclude_labels* raise a :exc:`KeyError` at load time.
        exclude_labels: Set of original labels to drop entirely.  Samples
            whose label belongs to this set are not included in the dataset.
        transform: Optional callable applied to each :class:`PIL.Image.Image`
            before it is returned.  Typically a
            :class:`torchvision.transforms.Compose` pipeline.
    """

    def __init__(
        self,
        root_dir: Path,
        split: str,
        label_map: dict[int, int],
        exclude_labels: set[int],
        transform: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        self.root_dir = Path(root_dir)
        self.split = split
        self.label_map = label_map
        self.exclude_labels = exclude_labels
        self.transform = transform

        self.image_dir = self.root_dir / "Image" / "aligned"
        label_file = self.root_dir / "EmoLabel" / _LABEL_FILE

        self.samples: list[tuple[Path, int]] = []
        self._load_samples(label_file)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_samples(self, label_file: Path) -> None:
        """Parse *label_file* and populate ``self.samples``."""
        with open(label_file, "r") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 2:
                    continue
                filename, raw_label_str = parts
                # Only include samples that belong to the requested split.
                if not filename.startswith(self.split):
                    continue
                raw_label = int(raw_label_str)
                if raw_label in self.exclude_labels:
                    continue
                new_label = self.label_map[raw_label]
                stem = Path(filename).stem
                image_path = self.image_dir / f"{stem}_aligned.jpg"
                self.samples.append((image_path, new_label))

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label  # type: ignore[return-value]
