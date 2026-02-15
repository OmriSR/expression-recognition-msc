"""MTCNN-based face detector wrapping ``facenet_pytorch``.

``facenet_pytorch`` is imported lazily so that the rest of the package can be
imported on systems where the library is not installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Only imported for type-checking; not executed at runtime unless needed.
    from facenet_pytorch import MTCNN as _MTCNN  # noqa: F401


class MTCNNDetector:
    """Face detector backed by MTCNN via :mod:`facenet_pytorch`.

    Args:
        image_size: Size of the cropped face images produced by the underlying
            MTCNN model.
        margin: Additional margin (in pixels) added around each detected face
            bounding box.
        thresholds: Detection thresholds for the three MTCNN stages
            ``[P-Net, R-Net, O-Net]``.
        device: Torch device string (e.g. ``"cpu"``, ``"cuda"``).  If
            ``None``, ``"cuda"`` is used when available, otherwise ``"cpu"``.
    """

    def __init__(
        self,
        image_size: int = 160,
        margin: int = 20,
        thresholds: list[float] | None = None,
        device: str | None = None,
    ) -> None:
        if thresholds is None:
            thresholds = [0.6, 0.7, 0.7]

        self.image_size = image_size
        self.margin = margin
        self.thresholds = thresholds

        # Resolve device.
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self._model = self._build_model()

    def _build_model(self) -> "_MTCNN":
        """Instantiate the underlying MTCNN model (lazy import)."""
        try:
            from facenet_pytorch import MTCNN  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "facenet_pytorch is required for MTCNNDetector.  "
                "Install it with: pip install facenet-pytorch"
            ) from exc

        return MTCNN(
            image_size=self.image_size,
            margin=self.margin,
            thresholds=self.thresholds,
            keep_all=True,
            device=self.device,
            post_process=False,
        )

    def detect(self, image: np.ndarray) -> list[dict]:
        """Detect all faces in *image*.

        Args:
            image: RGB image as ``np.ndarray`` of shape ``(H, W, 3)``.

        Returns:
            List of ``{"box": [x1, y1, x2, y2], "confidence": float}`` dicts,
            one per detected face.  Empty list when no faces are found.
        """
        from PIL import Image  # noqa: PLC0415

        pil_image = Image.fromarray(image)
        boxes, probs = self._model.detect(pil_image)

        if boxes is None:
            return []

        results: list[dict] = []
        for box, prob in zip(boxes, probs):
            if prob is None:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            results.append(
                {
                    "box": [x1, y1, x2, y2],
                    "confidence": float(prob),
                }
            )
        return results
