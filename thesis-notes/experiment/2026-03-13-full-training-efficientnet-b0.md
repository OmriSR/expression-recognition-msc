---
type: experiment
date: 2026-03-13
topic: full-training-efficientnet-b0
status: complete
tags: [training, efficientnet, raf-db, fer, baseline]
---

## Hypothesis

EfficientNet-B0 fine-tuned on 3-class RAF-DB (happy/upset/neutral) should reach ~85–90% validation accuracy within 50 epochs with cosine LR scheduling and AdamW, consistent with the smoke test result.

## Setup / parameters

| Parameter | Value |
|---|---|
| Model | EfficientNet-B0 (timm, ImageNet pretrained) |
| Dataset | RAF-DB, 3-class: happy(0) / upset(1) / neutral(2) |
| Optimizer | AdamW, lr warmup 1e-4→1e-3 over 5 epochs |
| Scheduler | CosineAnnealingLR |
| Max epochs | 50 |
| Early stopping | patience=10, monitor=val_loss |
| Device | MPS (Apple Silicon) |
| Config | `configs/training/binary_phase1.yaml` |

## Results (raw)

```
Epoch  train_loss  val_loss  val_acc   LR        Status
  1     0.8709      0.7323    0.7504   2.80e-04   ✓ best
  2     0.6536      0.6580    0.8005   4.60e-04   ✓ best
  3     0.5916      0.6293    0.8111   6.40e-04   ✓ best
  4     0.5430      0.6112    0.8261   8.20e-04   ✓ best
  5     0.5303      0.6156    0.8180   1.00e-03   —
  6     0.5234      0.6256    0.8270   9.99e-04   ✓ best
  7     0.4957      0.6238    0.8218   9.95e-04   —
  8     0.4720      0.6136    0.8262   9.89e-04   —
  9     0.4615      0.6114    0.8402   9.81e-04   ✓ best
 10     0.4479      0.5933    0.8304   9.70e-04   —
 11     0.4400      0.5600    0.8502   9.57e-04   ✓ best
 12     0.4201      0.6093    0.8432   9.42e-04   —
 13     0.4108      0.5738    0.8545   9.24e-04   ✓ best
 14     0.4087      0.5891    0.8512   9.05e-04   —
 15     0.3946      0.5803    0.8646   8.83e-04   ✓ best
 16     0.3932      0.5896    0.8630   8.60e-04   —
 17     0.3864      0.5794    0.8613   8.35e-04   —
 18     0.3695      0.5929    0.8484   8.08e-04   —
 19     0.3683      0.6312    0.8473   7.80e-04   —
 20     0.3523      0.6135    0.8586   7.50e-04   —
 21     0.3600      0.6000    0.8423   7.19e-04   ES
```

Best val_acc: **86.46%** at epoch 15. Early stopping fired at epoch 21.

Artifacts: `experiments/efficientnet_b0_20260307_172201/checkpoints/best.pt`, `metrics.json`

## Interpretation

- 86.46% val_acc is solidly within the expected range for EfficientNet-B0 on a 3-class RAF-DB subset.
- The model converged quickly — 8 of the first 15 epochs produced a new best, then plateaued.
- val_loss stopped improving after epoch 15 while train_loss kept falling (0.39→0.35), indicating mild overfitting onset.
- The result is deterministic with the smoke test (same best epoch, same accuracy), confirming pipeline stability.
- LR was still relatively high at epoch 15 (~8.8e-4), suggesting the cosine decay may be slightly too slow — the model could benefit from a shorter warmup or lower peak LR.

## Next steps

1. **Evaluate on test set** — run `scripts/evaluate.py` (or notebook) against held-out RAF-DB test split using `best.pt`
2. **Test on private photo** — sanity-check the model on a real-world image
3. **Consider hyperparameter tuning** — lower peak LR or shorter warmup to see if val_acc > 87%
4. **Per-class metrics** — confusion matrix to understand where errors cluster (happy vs upset vs neutral)

## Code reference

- `scripts/train.py` — main entry point
- `src/fer/training/trainer.py` — `_fit_rich()` method with live progress table
- Run command: `python scripts/train.py --config configs/base.yaml configs/data/rafdb_binary.yaml configs/model/efficientnet_b0.yaml configs/training/binary_phase1.yaml`
