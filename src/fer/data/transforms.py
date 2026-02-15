"""Torchvision transform pipelines for RAF-DB training and evaluation."""

from __future__ import annotations

from torchvision import transforms

# ImageNet statistics used for pre-trained backbone normalisation.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(
    image_size: int = 112,
    augmentation: str = "medium",
) -> transforms.Compose:
    """Return a training transform pipeline.

    Args:
        image_size: Target square image size (pixels).
        augmentation: Augmentation strength level.

            - ``"light"``  – horizontal flip only.
            - ``"medium"`` – flip + rotation + colour jitter.
            - ``"heavy"``  – medium + random erasing.

    Returns:
        A :class:`torchvision.transforms.Compose` pipeline.

    Raises:
        ValueError: If *augmentation* is not one of the supported levels.
    """
    if augmentation not in {"light", "medium", "heavy"}:
        raise ValueError(
            f"augmentation must be 'light', 'medium', or 'heavy', got {augmentation!r}"
        )

    base: list[object] = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
    ]

    if augmentation in {"medium", "heavy"}:
        base += [
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.05,
            ),
        ]

    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ]

    if augmentation == "heavy":
        base.append(
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3))
        )

    return transforms.Compose(base)


def get_eval_transforms(image_size: int = 112) -> transforms.Compose:
    """Return a deterministic evaluation transform pipeline.

    Args:
        image_size: Target square image size (pixels).

    Returns:
        A :class:`torchvision.transforms.Compose` pipeline.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )
