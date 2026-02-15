"""Factory function for creating face detector instances by name."""

from __future__ import annotations

from fer.detection.base_detector import FaceDetector


def create_detector(name: str, **kwargs) -> FaceDetector:
    """Create and return a face detector by name.

    Args:
        name: Detector identifier.  Currently supported values:

            * ``"mtcnn"``      – :class:`~fer.detection.mtcnn_detector.MTCNNDetector`
            * ``"mediapipe"``  – :class:`~fer.detection.mediapipe_detector.MediaPipeDetector`

        **kwargs: Keyword arguments forwarded to the detector constructor.

    Returns:
        An object satisfying the :class:`~fer.detection.base_detector.FaceDetector`
        protocol.

    Raises:
        ValueError: If *name* is not a recognised detector identifier.
    """
    name_lower = name.lower()

    if name_lower == "mtcnn":
        from fer.detection.mtcnn_detector import MTCNNDetector  # noqa: PLC0415

        return MTCNNDetector(**kwargs)

    if name_lower == "mediapipe":
        from fer.detection.mediapipe_detector import MediaPipeDetector  # noqa: PLC0415

        return MediaPipeDetector(**kwargs)

    raise ValueError(
        f"Unknown detector {name!r}.  Supported detectors: 'mtcnn', 'mediapipe'."
    )
