---
type: experiment
date: 2026-03-14
topic: private-photo-prediction
status: complete
tags: [inference, wild-image, qualitative, class-boundary]
---

## Hypothesis

A real-world photo (LinkedIn profile) should be predicted as neutral or happy. It serves as a sanity check that the model runs end-to-end on an out-of-distribution image.

## Setup / parameters

| Parameter | Value |
|---|---|
| Image | LinkedIn profile photo (~/Desktop/Pictures/linkedin profile.jpeg) |
| Model | EfficientNet-B0, best.pt (epoch 15, 87.1% test acc) |
| Preprocessing | `get_eval_transforms()` — resize to 224, normalize ImageNet stats |
| No face detection | Photo passed directly; model assumes face is already centred |

## Results (raw)

```
Prediction : upset
Confidence : 83.8%
  happy      12.1%
  upset      83.8%
  neutral     4.1%
```

## Interpretation

The model predicted **upset** with high confidence (83.8%) on a professional LinkedIn photo. This is likely correct behaviour given the label design:

- "Upset" is a merged class covering fear, disgust, sadness, and anger.
- LinkedIn photos are typically composed/serious — a non-smiling, composed expression with direct gaze overlaps with the low-intensity end of the "upset" cluster more than with "neutral" as represented in RAF-DB (which is studio-lab neutral).
- This exposes a **class boundary ambiguity**: professional serious ≠ RAF-DB neutral. RAF-DB neutral images were collected under controlled conditions; real-world neutral expressions vary widely.
- The low neutral probability (4.1%) is notable — the model is not uncertain, it's confidently assigning a non-neutral label to what a human would likely call neutral.

This is a meaningful qualitative finding for the thesis: the "upset" label is too broad, and the domain gap between lab-collected RAF-DB and real-world photos can cause systematic misclassification of composed/serious expressions.

## Next steps

1. Try additional real-world images (smiling, clearly sad) to probe class boundaries further
2. Consider re-labelling or splitting "upset" in future work (fine-grained vs coarse)
3. Discuss the domain gap (lab vs wild) as a limitation in the thesis

## Code reference

- `notebooks/02_evaluation.ipynb` — Section 4 (private photo prediction cell)
- `src/fer/data/transforms.py` — `get_eval_transforms()`
