# 004 - Loss Function Selection

**Date**: 2026-02-15
**Status**: Accepted
**Tags**: training, loss

---

## Context

The 3-class FER classifier needs a loss function that:

1. Trains stably on a moderately imbalanced dataset
   (~41% happy / ~32% upset / ~26% neutral).
2. Does not overfit to dominant classes.
3. Is simple to reason about for thesis transparency.

The training config (`TrainingConfig`) exposes `label_smoothing` (default
`0.1`) and `use_focal_loss` (default `False`) / `focal_gamma` (default `2.0`)
to allow switching between strategies.

---

## Options Considered

| Loss Function                          | Pros                                                              | Cons                                                          |
|----------------------------------------|-------------------------------------------------------------------|---------------------------------------------------------------|
| **CrossEntropyLoss + label smoothing** | Standard; prevents overconfidence; numerically stable            | Does not explicitly up-weight hard examples                   |
| Focal Loss (Lin et al., 2017)          | Up-weights hard/misclassified examples; designed for imbalance   | Adds gamma hyperparameter; less interpretable; can destabilise early training |
| Weighted CrossEntropyLoss              | Direct class-weight rebalancing; well-understood                 | Requires computing class frequencies; less general             |
| Binary Cross-Entropy (OvR)            | Useful for multi-label; allows class threshold tuning            | Not appropriate for mutually exclusive 3-class setup          |

---

## Decision

**CrossEntropyLoss with label smoothing (epsilon = 0.1)** as the primary
baseline.  Focal Loss is available as a config option (`use_focal_loss: true`,
`focal_gamma: 2.0`) for ablation experiments.

---

## Rationale

### CrossEntropyLoss + label smoothing (baseline)

- Label smoothing (`epsilon = 0.1`) softens the one-hot targets to
  `(1 - epsilon) * one_hot + epsilon / C`.  This prevents the model from
  becoming overconfident on any single class and acts as a mild regulariser.
- The class distribution in the 3-class RAF-DB subset is fairly balanced
  (~41% / ~32% / ~26%).  The imbalance is mild enough that standard CE with
  smoothing is expected to train stably without manual class weighting.
- Label smoothing is well-understood, reproducible, and straightforward to
  report in a thesis.  It is implemented natively in `torch.nn.CrossEntropyLoss`
  via the `label_smoothing` argument (no custom code required).

### Focal Loss (ablation option)

- Focal Loss (`FL = -alpha * (1 - p_t)^gamma * log(p_t)`) explicitly
  down-weights easy examples and focuses training on hard misclassified ones.
- It is retained as a config option (`use_focal_loss: true`) so that an
  ablation experiment can compare CE+smoothing vs Focal Loss under identical
  training conditions.
- It is not the default because (a) the class imbalance is mild and (b) Focal
  Loss adds a gamma hyperparameter that would require additional tuning.

---

## Trade-offs

- Label smoothing slightly reduces the calibration of the final softmax
  probabilities.  If well-calibrated probabilities are required (e.g. for
  uncertainty analysis), a temperature scaling post-processing step should
  be applied after training.
- Focal Loss could offer marginal benefits on the `upset` and `neutral`
  classes (the minority classes).  This will be tested in the ablation phase.

---

## Implementation Reference

```python
# In trainer.py (baseline):
criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg.training.label_smoothing)

# Focal Loss (when use_focal_loss=True):
# Uses a custom FocalLoss module or torchvision.ops.sigmoid_focal_loss adaptation.
```

---

## Outcome

*(Fill in after training: compare CE+smoothing vs Focal Loss in terms of
validation UAR and per-class recall.)*
