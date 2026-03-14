---
type: experiment
date: 2026-03-14
topic: test-split-evaluation
status: complete
tags: [evaluation, efficientnet, raf-db, test-set, confusion-matrix, roc]
---

## Hypothesis

The model trained on RAF-DB (happy/upset/neutral) should generalise to the held-out test split at similar accuracy to validation (~86%), with strong AUC given the class separation seen during training.

## Setup / parameters

| Parameter | Value |
|---|---|
| Checkpoint | `experiments/efficientnet_b0_20260307_172201/checkpoints/best.pt` (epoch 15) |
| Test split | RAF-DB test set, 2,739 samples |
| Classes | happy (0), upset (1), neutral (2) |
| Device | MPS |

## Results (raw)

| Metric | Value |
|---|---|
| Accuracy | **0.8708** |
| UAR (Balanced Accuracy) | 0.8576 |
| F1 Macro | 0.8590 |
| Precision Macro | 0.8609 |
| Recall Macro | 0.8576 |
| AUC Macro (OvR) | **0.9628** |

**Per-class:**

| Class | F1 | AUC |
|---|---|---|
| happy | 0.9221 | 0.9843 |
| upset | 0.8551 | 0.9604 |
| neutral | 0.7997 | 0.9437 |

Plots: `experiments/efficientnet_b0_20260307_172201/eval/best/confusion_matrix.png`, `roc_curves.png`

## Interpretation

- Test accuracy (87.1%) is slightly *higher* than val accuracy (86.46%) — the model generalises well, no overfitting to the validation set.
- AUC of 0.963 is strong; the model separates classes well in probability space.
- **Happy** is the easiest class (F1=0.922, AUC=0.984) — likely due to distinct visual features.
- **Neutral** is the hardest (F1=0.800, AUC=0.944) — consistent with literature: neutral is often confused with low-intensity expressions.
- **Upset** sits in between (F1=0.855) — merged class (fear/disgust/sadness/anger) so within-class variation is high.

## Next steps

1. Inspect confusion matrix to see which classes neutral confuses with most
2. Test on private photo
3. Consider reporting UAR as primary metric (balanced; appropriate for unequal class sizes)

## Code reference

- `scripts/evaluate.py`
- `src/fer/evaluation/report.py` — `generate_report()`
