"""DataModule for RAF-DB with train/val/test DataLoaders.

Wraps :class:`~fer.data.rafdb_dataset.RAFDBDataset` and handles:

* Splitting the RAF-DB ``"train"`` split into train + val subsets using a
  reproducible random split.
* Optional :class:`~torch.utils.data.WeightedRandomSampler` for class
  imbalance.
* Returning :class:`~torch.utils.data.DataLoader` objects ready for the
  training loop.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler, random_split

from fer.config import DataConfig
from fer.data.label_map import EXCLUDED_LABELS, RAFDB_TO_BINARY
from fer.data.rafdb_dataset import RAFDBDataset
from fer.data.transforms import get_eval_transforms, get_train_transforms


class RAFDBDataModule:
    """Organises RAF-DB into train/val/test DataLoaders.

    Args:
        config: A :class:`~fer.config.DataConfig` instance.  Key fields:

            * ``root_dir`` – path to the raw RAF-DB directory.
            * ``image_size`` – target image size for transforms.
            * ``num_workers`` – DataLoader worker count.
            * ``split_ratios`` – ``{"train": float, "val": float, ...}``.
              The ``"val"`` fraction is taken from the RAF-DB training split.
            * ``label_map`` – optional override; falls back to
              :data:`~fer.data.label_map.RAFDB_TO_BINARY` when empty.
            * ``exclude_labels`` – optional override; falls back to
              :data:`~fer.data.label_map.EXCLUDED_LABELS` when empty.
        batch_size: Batch size for all DataLoaders.
        augmentation: Augmentation level passed to
            :func:`~fer.data.transforms.get_train_transforms`.
        use_weighted_sampler: If ``True``, use
            :class:`~torch.utils.data.WeightedRandomSampler` on the training
            DataLoader to up-sample minority classes.
        seed: Random seed used for the train/val split.
    """

    def __init__(
        self,
        config: DataConfig,
        batch_size: int = 32,
        augmentation: str = "medium",
        use_weighted_sampler: bool = True,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self.augmentation = augmentation
        self.use_weighted_sampler = use_weighted_sampler
        self.seed = seed

        # Resolve label map and exclusions – prefer config values when set.
        if config.label_map:
            self.label_map: dict[int, int] = {
                int(k): int(v) for k, v in config.label_map.items()
            }
        else:
            self.label_map = RAFDB_TO_BINARY

        if config.exclude_labels:
            self.exclude_labels: set[int] = set(config.exclude_labels)
        else:
            self.exclude_labels = EXCLUDED_LABELS

        self.root_dir = Path(config.root_dir)
        self.image_size = config.image_size
        self.num_workers = config.num_workers
        self.val_fraction = config.split_ratios.get("val", 0.1)

        # Populated by setup().
        self._train_dataset: Dataset | None = None
        self._val_dataset: Dataset | None = None
        self._test_dataset: Dataset | None = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Create train, val, and test datasets.

        Calling this method is required before accessing any DataLoader.
        The RAF-DB training split is randomly partitioned into train and val
        subsets according to :attr:`val_fraction`.
        """
        train_transforms = get_train_transforms(self.image_size, self.augmentation)
        eval_transforms = get_eval_transforms(self.image_size)

        full_train = RAFDBDataset(
            root_dir=self.root_dir,
            split="train",
            label_map=self.label_map,
            exclude_labels=self.exclude_labels,
            transform=train_transforms,
        )

        n_total = len(full_train)
        n_val = math.floor(n_total * self.val_fraction)
        n_train = n_total - n_val

        generator = torch.Generator().manual_seed(self.seed)
        train_subset, val_subset = random_split(
            full_train, [n_train, n_val], generator=generator
        )

        # Val subset should use eval transforms – wrap with a view dataset.
        val_base = RAFDBDataset(
            root_dir=self.root_dir,
            split="train",
            label_map=self.label_map,
            exclude_labels=self.exclude_labels,
            transform=eval_transforms,
        )
        val_dataset = Subset(val_base, val_subset.indices)  # type: ignore[attr-defined]

        self._train_dataset = train_subset
        self._val_dataset = val_dataset
        self._test_dataset = RAFDBDataset(
            root_dir=self.root_dir,
            split="test",
            label_map=self.label_map,
            exclude_labels=self.exclude_labels,
            transform=eval_transforms,
        )

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader.

        Uses :class:`~torch.utils.data.WeightedRandomSampler` when
        :attr:`use_weighted_sampler` is ``True``.
        """
        assert self._train_dataset is not None, "Call setup() before accessing DataLoaders."

        sampler = None
        shuffle = True
        if self.use_weighted_sampler:
            sampler = self._build_sampler(self._train_dataset)
            shuffle = False  # mutually exclusive with sampler

        return DataLoader(
            self._train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader."""
        assert self._val_dataset is not None, "Call setup() before accessing DataLoaders."
        return DataLoader(
            self._val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Return the test DataLoader."""
        assert self._test_dataset is not None, "Call setup() before accessing DataLoaders."
        return DataLoader(
            self._test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_sampler(self, dataset: Dataset) -> WeightedRandomSampler:
        """Build a :class:`~torch.utils.data.WeightedRandomSampler` for *dataset*.

        Each sample is assigned a weight inversely proportional to its class
        frequency so that every class is seen approximately equally often per
        epoch.
        """
        labels: list[int] = [dataset[i][1] for i in range(len(dataset))]  # type: ignore[arg-type]
        class_counts = Counter(labels)
        class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
        sample_weights = torch.tensor(
            [class_weights[lbl] for lbl in labels], dtype=torch.float
        )
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
