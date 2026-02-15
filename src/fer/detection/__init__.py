"""Face detection components for the FER project."""

from fer.detection.base_detector import FaceDetector
from fer.detection.detector_factory import create_detector

__all__ = [
    "FaceDetector",
    "create_detector",
]
