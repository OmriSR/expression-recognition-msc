# 002 - Face Detection Strategy

**Date**: 2026-02-15
**Status**: Accepted
**Tags**: data, detection, inference

---

## Context

The pipeline has two distinct modes that have different face-detection
requirements:

1. **Training** – uses RAF-DB, which ships pre-aligned 112x112 face crops.
   No detection step is required at training time.
2. **Inference** – receives arbitrary images or video frames and must locate
   and crop faces before passing them to the classifier.

The choice of detector affects inference latency, accuracy, and deployment
complexity.

---

## Options Considered

| Detector                       | Speed     | Accuracy | Dependencies                 | Notes                                             |
|-------------------------------|-----------|----------|------------------------------|---------------------------------------------------|
| **MTCNN** (facenet-pytorch)   | Moderate  | High     | `facenet-pytorch`            | Robust, landmark-aligned crops, widely benchmarked|
| **MediaPipe Face Detection**  | Very fast | High     | `mediapipe`                  | Google-optimised; good on edge/mobile             |
| RetinaFace                    | Moderate  | Very high| `insightface` (heavy)        | SOTA but large dependency footprint               |
| OpenCV Haar cascades          | Fast      | Low      | Built-in OpenCV              | Outdated; poor on non-frontal or occluded faces   |
| YOLOv8-face                   | Very fast | High     | `ultralytics` (heavy)        | Excellent but adds a large dependency             |

---

## Decision

- **Training**: Use RAF-DB pre-aligned 112x112 crops directly.  No face
  detector is run during training.
- **Inference**: Use **MTCNN via `facenet-pytorch`** as the primary detector.
  Fall back to **MediaPipe** when MTCNN fails or when lower latency is required
  (e.g. real-time webcam inference).

---

## Rationale

### Training (no detector)

RAF-DB images are already aligned and cropped to the face region by the
dataset curators using a standardised alignment procedure.  Running a second
detector would be redundant and could introduce alignment errors.  The
preprocessing script (`scripts/preprocess_rafdb.py`) supports optional
detector-based re-cropping (`--detector mtcnn|mediapipe`) for ablation
purposes, but the default is to copy images as-is.

### Inference (MTCNN + MediaPipe fallback)

- **MTCNN** produces landmark-aligned crops that match the RAF-DB image
  distribution well, maximising domain consistency between training and
  inference.  The `facenet-pytorch` implementation is already a project
  dependency and runs on CPU/CUDA/MPS.
- **MediaPipe** is significantly faster and runs on CPU without GPU, making
  it suitable as a lightweight fallback for real-time or resource-constrained
  inference scenarios.  Its bounding boxes are less precisely aligned than
  MTCNN but are sufficient for 112x112 input to EfficientNet-B0.

---

## Trade-offs

- MTCNN is slower than MediaPipe (~20 ms vs ~2 ms per frame on CPU).  For
  batch evaluation this is acceptable; for real-time streams MediaPipe is
  preferred.
- Using two detectors adds maintenance overhead.  Both are abstracted behind
  a common `FaceDetector` interface in `src/fer/detection/` so the rest of
  the codebase is detector-agnostic.

---

## Outcome

*(Fill in after inference benchmarking: report detection rate, latency, and
any domain shift observed between MTCNN-aligned and RAF-DB-aligned images.)*
