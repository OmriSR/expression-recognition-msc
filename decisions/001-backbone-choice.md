# 001 - Backbone Selection

**Date**: 2026-02-15
**Status**: Accepted
**Tags**: model, architecture

---

## Context

The FER model requires a convolutional backbone to extract visual features from
112x112 aligned face images (RAF-DB pre-aligned crops).  The backbone must:

- Produce high-quality feature representations for subtle facial expression
  differences.
- Fit within the compute budget available on an Apple MacBook Pro (MPS) and a
  typical academic GPU (e.g. single RTX 3080).
- Be available via the `timm` library so it can be swapped with a one-line
  config change.

---

## Options Considered

| Backbone           | Params | ImageNet Top-1 | Pros                                                  | Cons                                           |
|--------------------|--------|----------------|-------------------------------------------------------|------------------------------------------------|
| **EfficientNet-B0** | 5.3 M | 77.1%          | Best accuracy/efficiency tradeoff; well-studied in FER | Slightly lower raw accuracy than ResNet-50     |
| ResNet-50          | 25.6 M | 80.4%          | Well-understood; many FER baselines use it            | 5x more parameters; slower training           |
| MobileNetV3-Large  | 5.4 M  | 75.2%          | Fastest inference; deployment-friendly                | Lower feature quality; less accurate on FER   |
| ViT-Small          | 22 M   | 79.9%          | Strong on large datasets                              | May overfit on RAF-DB (~12K training samples) |

---

## Decision

**EfficientNet-B0** via the `timm` library (`timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)`).

---

## Rationale

- **Accuracy / efficiency tradeoff**: EfficientNet-B0 achieves competitive
  ImageNet accuracy with only 5.3 M parameters, making it well-suited for
  fine-tuning on the ~12K training images in the 3-class RAF-DB subset.
- **Input resolution compatibility**: Pre-trained on 224x224 but generalises
  well to 112x112 faces because the compound scaling keeps receptive fields
  proportional.  Multiple FER papers report strong results with EfficientNet at
  112x112.
- **Easy backbone swapping**: Using `timm` with `num_classes=0` means the
  backbone can be replaced (e.g. to ResNet-50 or ViT-Small for ablations) by
  changing a single config key (`model.backbone`).  The projection head
  dimensions are inferred automatically from `backbone.num_features`.
- **MPS compatibility**: EfficientNet-B0 operations are all supported by
  PyTorch's Metal Performance Shaders backend, enabling GPU-accelerated
  training on Apple Silicon.

---

## Alternatives Considered

- **ResNet-50**: Heavier (25.6 M params), slower iteration, risk of overfitting
  on the smaller dataset without strong regularisation.  Retained as a
  secondary benchmark in `SUPPORTED_BACKBONES`.
- **MobileNetV3-Large**: Faster but measurably less accurate in preliminary
  FER literature.  Suitable as a deployment variant but not as a primary
  research model.

---

## Trade-offs

- EfficientNet-B0 is slightly less well-studied in FER benchmarks than
  ResNet-50, but the `timm` backbone factory makes it trivial to run both and
  compare.
- The 128-dim projection layer in the classification head is fixed across all
  backbones, so ablation runs are directly comparable up to the backbone
  feature extractor.

---

## Outcome

*(Fill in after training: report best validation UAR and F1-macro achieved with
this backbone.)*
