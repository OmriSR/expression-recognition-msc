#!/usr/bin/env python3
"""Preprocess RAF-DB: remap labels, optionally detect/crop faces, organise by class.

Usage
-----
Basic (no face detection, just remap and copy)::

    python scripts/preprocess_rafdb.py --config configs/data/rafdb_binary.yaml

With MTCNN face detection and cropping::

    python scripts/preprocess_rafdb.py \\
        --config configs/data/rafdb_binary.yaml \\
        --detector mtcnn

With MediaPipe::

    python scripts/preprocess_rafdb.py \\
        --config configs/data/rafdb_binary.yaml \\
        --detector mediapipe

Output layout
-------------
processed_dir/
    train/
        happy/
            train_00001_aligned.jpg
            ...
        upset/
            ...
        neutral/
            ...
    test/
        happy/
            ...
        ...
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Ensure the src package is importable when run from the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from fer.config import DataConfig, load_yaml
from fer.data.label_map import CLASS_NAMES, EXCLUDED_LABELS, RAFDB_TO_BINARY

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess RAF-DB: remap labels and organise images into class folders.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="configs/data/rafdb_binary.yaml",
        help="Path to data YAML config file.",
    )
    parser.add_argument(
        "--detector",
        choices=["mtcnn", "mediapipe"],
        default=None,
        help="Face detector to use for cropping.  Omit to copy images as-is.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
        help="Which RAF-DB split(s) to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the processed_dir if it already exists.",
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Override root_dir from config.",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Override processed_dir from config.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

_LABEL_FILE = "list_patition_lable.txt"


def load_label_file(root_dir: Path) -> list[tuple[str, int]]:
    """Parse the RAF-DB label file.

    Returns:
        List of ``(filename, original_label)`` pairs for **all** splits.
    """
    label_path = root_dir / "EmoLabel" / _LABEL_FILE
    entries: list[tuple[str, int]] = []
    with open(label_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 2:
                entries.append((parts[0], int(parts[1])))
    return entries


def process_split(
    split: str,
    entries: list[tuple[str, int]],
    image_dir: Path,
    out_dir: Path,
    label_map: dict[int, int],
    exclude_labels: set[int],
    detector,  # FaceDetector | None
    class_names: list[str],
) -> dict[str, int]:
    """Process all images for one split.

    Args:
        split: ``"train"`` or ``"test"``.
        entries: Parsed ``(filename, original_label)`` pairs for all splits.
        image_dir: ``root_dir/Image/aligned/``.
        out_dir: Destination root; sub-folders per class are created here.
        label_map: Original-to-new label mapping.
        exclude_labels: Original labels to skip.
        detector: Optional face detector; ``None`` means copy as-is.
        class_names: Human-readable class names indexed by new label.

    Returns:
        Dictionary mapping class name to the number of images copied.
    """
    # Create output class folders.
    for name in class_names:
        (out_dir / split / name).mkdir(parents=True, exist_ok=True)

    counters: dict[str, int] = {name: 0 for name in class_names}
    skipped = 0

    split_entries = [(fn, lbl) for fn, lbl in entries if fn.startswith(split)]

    for filename, orig_label in split_entries:
        if orig_label in exclude_labels:
            skipped += 1
            continue

        new_label = label_map[orig_label]
        class_name = class_names[new_label]
        src = image_dir / filename
        dst = out_dir / split / class_name / filename

        if not src.exists():
            print(f"  [WARN] image not found, skipping: {src}", file=sys.stderr)
            skipped += 1
            continue

        if detector is not None:
            _copy_with_detection(src, dst, detector)
        else:
            shutil.copy2(src, dst)

        counters[class_name] += 1

    print(f"  {split}: copied {sum(counters.values())} images, skipped {skipped}")
    for name, count in counters.items():
        print(f"    {name}: {count}")

    return counters


def _copy_with_detection(src: Path, dst: Path, detector) -> None:
    """Detect the largest face in *src*, crop, and save to *dst*.

    Falls back to copying the original image if no face is found.
    """
    img = np.array(Image.open(src).convert("RGB"))
    detections = detector.detect(img)

    if detections:
        # Use the highest-confidence detection.
        best = max(detections, key=lambda d: d["confidence"])
        x1, y1, x2, y2 = best["box"]
        # Clamp to image boundaries.
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img.shape[1], x2)
        y2 = min(img.shape[0], y2)
        crop = img[y1:y2, x1:x2]
        Image.fromarray(crop).save(dst)
    else:
        shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Load config.
    raw = load_yaml(args.config)
    data_cfg = DataConfig(**raw.get("data", raw))

    root_dir = Path(args.root_dir or data_cfg.root_dir)
    processed_dir = Path(args.processed_dir or data_cfg.processed_dir)

    # Build label map and exclusions from config (or defaults).
    if data_cfg.label_map:
        label_map: dict[int, int] = {int(k): int(v) for k, v in data_cfg.label_map.items()}
    else:
        label_map = RAFDB_TO_BINARY

    if data_cfg.exclude_labels:
        exclude_labels: set[int] = set(data_cfg.exclude_labels)
    else:
        exclude_labels = EXCLUDED_LABELS

    # Validate source directory.
    image_dir = root_dir / "Image" / "aligned"
    if not image_dir.exists():
        print(f"[ERROR] Image directory not found: {image_dir}", file=sys.stderr)
        print("  Have you downloaded RAF-DB?  See scripts/acquire_rafdb.md.", file=sys.stderr)
        return 1

    # Handle overwrite.
    if processed_dir.exists():
        if args.overwrite:
            print(f"Removing existing processed directory: {processed_dir}")
            shutil.rmtree(processed_dir)
        else:
            print(
                f"[ERROR] processed_dir already exists: {processed_dir}\n"
                "  Use --overwrite to replace it.",
                file=sys.stderr,
            )
            return 1

    # Optionally build detector.
    detector = None
    if args.detector is not None:
        print(f"Loading face detector: {args.detector}")
        from fer.detection import create_detector  # noqa: PLC0415

        detector = create_detector(args.detector)

    # Parse label file.
    entries = load_label_file(root_dir)
    print(f"Loaded {len(entries)} label entries from RAF-DB.")

    splits_to_process = ["train", "test"] if args.split == "both" else [args.split]

    for split in splits_to_process:
        print(f"\nProcessing split: {split}")
        process_split(
            split=split,
            entries=entries,
            image_dir=image_dir,
            out_dir=processed_dir,
            label_map=label_map,
            exclude_labels=exclude_labels,
            detector=detector,
            class_names=CLASS_NAMES,
        )

    print(f"\nDone.  Processed data written to: {processed_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
