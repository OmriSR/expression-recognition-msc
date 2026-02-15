"""RAF-DB label mapping for 3-class FER.

Original RAF-DB labels:
    1 = Surprise  (excluded)
    2 = Fear      -> 1 (upset)
    3 = Disgust   -> 1 (upset)
    4 = Happiness -> 0 (happy)
    5 = Sadness   -> 1 (upset)
    6 = Anger     -> 1 (upset)
    7 = Neutral   -> 2 (neutral)
"""

from __future__ import annotations

CLASS_NAMES: list[str] = ["happy", "upset", "neutral"]

# Mapping from original RAF-DB integer label to new 3-class integer label.
RAFDB_TO_BINARY: dict[int, int] = {
    4: 0,  # Happiness -> happy
    2: 1,  # Fear      -> upset
    3: 1,  # Disgust   -> upset
    5: 1,  # Sadness   -> upset
    6: 1,  # Anger     -> upset
    7: 2,  # Neutral   -> neutral
}

# Labels that are dropped entirely (not included in any class).
EXCLUDED_LABELS: set[int] = {1}  # Surprise


def map_label(original: int) -> int | None:
    """Map an original RAF-DB label to a 3-class label.

    Args:
        original: The original RAF-DB integer label (1-7).

    Returns:
        The remapped integer label (0, 1, or 2), or ``None`` if the label is
        in :data:`EXCLUDED_LABELS`.
    """
    if original in EXCLUDED_LABELS:
        return None
    return RAFDB_TO_BINARY[original]
