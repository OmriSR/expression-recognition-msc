"""Abstract protocol for face detectors.

Any concrete detector should implement the :class:`FaceDetector` protocol so
that it can be used interchangeably by the preprocessing pipeline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class FaceDetector(Protocol):
    """Structural protocol for face detectors.

    Implementors do **not** need to inherit from this class – duck-typing is
    sufficient.  The ``@runtime_checkable`` decorator allows ``isinstance``
    checks against this protocol.
    """

    def detect(self, image: np.ndarray) -> list[dict]:
        """Detect faces in *image*.

        Args:
            image: An RGB image as a NumPy array with shape ``(H, W, 3)`` and
                dtype ``uint8``.

        Returns:
            A list of detection dictionaries, each with the keys:

            * ``"box"`` – ``[x1, y1, x2, y2]`` bounding-box coordinates as
              integers, in pixel space.
            * ``"confidence"`` – detection confidence score as a ``float``
              in ``[0, 1]``.

            Returns an empty list when no faces are detected.
        """
        ...
