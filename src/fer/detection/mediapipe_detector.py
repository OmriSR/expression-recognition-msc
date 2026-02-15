"""MediaPipe-based face detector.

``mediapipe`` is imported lazily so that the rest of the package can be
imported on systems where the library is not installed.
"""

from __future__ import annotations

import numpy as np


class MediaPipeDetector:
    """Face detector backed by MediaPipe's face-detection solution.

    Args:
        model_selection: MediaPipe model variant.  ``0`` is optimised for
            faces within 2 m of the camera; ``1`` handles faces up to 5 m.
        min_detection_confidence: Minimum confidence threshold for a detection
            to be returned.
    """

    def __init__(
        self,
        model_selection: int = 0,
        min_detection_confidence: float = 0.5,
    ) -> None:
        self.model_selection = model_selection
        self.min_detection_confidence = min_detection_confidence
        self._detector = self._build_detector()

    def _build_detector(self):  # type: ignore[return]
        """Instantiate the MediaPipe face-detection model (lazy import)."""
        try:
            import mediapipe as mp  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required for MediaPipeDetector.  "
                "Install it with: pip install mediapipe"
            ) from exc

        return mp.solutions.face_detection.FaceDetection(
            model_selection=self.model_selection,
            min_detection_confidence=self.min_detection_confidence,
        )

    def detect(self, image: np.ndarray) -> list[dict]:
        """Detect all faces in *image*.

        Args:
            image: RGB image as ``np.ndarray`` of shape ``(H, W, 3)``.

        Returns:
            List of ``{"box": [x1, y1, x2, y2], "confidence": float}`` dicts,
            one per detected face.  Empty list when no faces are found.
        """
        height, width = image.shape[:2]
        mp_result = self._detector.process(image)

        if not mp_result.detections:
            return []

        results: list[dict] = []
        for detection in mp_result.detections:
            bbox = detection.location_data.relative_bounding_box
            x1 = int(bbox.xmin * width)
            y1 = int(bbox.ymin * height)
            x2 = int((bbox.xmin + bbox.width) * width)
            y2 = int((bbox.ymin + bbox.height) * height)

            # Clamp to image boundaries.
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            confidence = detection.score[0] if detection.score else 0.0
            results.append(
                {
                    "box": [x1, y1, x2, y2],
                    "confidence": float(confidence),
                }
            )
        return results
