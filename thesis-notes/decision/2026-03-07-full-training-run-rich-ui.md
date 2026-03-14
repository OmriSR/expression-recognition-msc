---
type: decision
date: 2026-03-07
topic: full-training-run-rich-ui
status: decided
tags: [training, pipeline, tooling]
---

## What was decided

Launch the full 50-epoch training run (EfficientNet-B0, 3-class RAF-DB) after validating the pipeline with a smoke test, and add rich terminal progress UI to the trainer for better observability.

## Alternatives considered

- **Plain print() only**: Sufficient for smoke tests but hard to monitor over 50 epochs — rejected in favour of rich for the full run.
- **TensorBoard / WandB logging**: Deferred to a later phase; adds setup overhead not needed for a first full run.

## Rationale

Smoke test (epoch 15, 86.46% val_acc, early stopping at epoch 21) confirmed the pipeline is correct. The full run uses the same config (`binary_phase1.yaml`: 50 epochs, cosine LR, AdamW, lr=1e-4→1e-3 warmup). Rich was already installed (13.7.1) and detected by the trainer but unused — wiring it up costs ~60 lines and gives per-epoch table + per-batch progress bar at no runtime cost.

## Trade-offs accepted

- Rich adds a soft dependency; fall-back to plain `print()` is preserved via `_HAS_RICH` flag.
- `Live` context and `Progress` are slightly more complex to reason about than a plain loop.

## Related code / commits

- `src/fer/training/trainer.py` — `_fit_rich()`, `_fit_plain()`, updated `train_one_epoch()` signature
- Config: `configs/training/binary_phase1.yaml`
