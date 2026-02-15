# FER Thesis - Decision Journal

All architectural, technical, and experimental decisions are documented here for thesis writing.

---

## D001: Dataset Selection - Images
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: data

### Context
Need a real-world facial expression dataset for image-based FER.

### Options Considered
| Option | Pros | Cons |
|--------|------|------|
| **RAF-DB** | 30K real-world images, high annotator agreement, well-balanced, SOTA benchmarks available | Requires academic registration for access |
| FER2013 | Large (35K), freely available, Kaggle benchmark | Noisy labels (~60% agreement), low resolution (48x48) |
| CK+ | Clean lab-quality data, widely used | Lab-controlled only, limited diversity (~593 sequences), posed expressions |
| AffectNet | Largest (450K), valence-arousal annotations | Noisy web-crawled labels, massive storage needs |

### Decision
**RAF-DB** - Best balance of quality, size, and real-world variability. Trained annotators provide reliable labels. Both basic (7 emotions) and compound expressions available for future work.

### Trade-offs
- Manual download required (academic agreement)
- Smaller than AffectNet, but label quality is higher

---

## D002: Dataset Selection - Videos (Future Phase)
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: data

### Context
Need a video dataset for temporal FER in Phase 2.

### Options Considered
| Option | Pros | Cons |
|--------|------|------|
| **DFEW** | 16K clips, compound emotions, frame-level annotations, real-world | Requires registration |
| CK+ | Clean, widely cited | Lab-controlled, acted, small (593 sequences) |
| AFEW | Real-world movie clips | Lower quality annotations, smaller |
| Aff-Wild2 | Continuous valence-arousal | Different task framing (regression vs classification) |

### Decision
**DFEW** (Dynamic Facial Expression in the Wild) - Recent dataset (2020), designed specifically for video-based FER with temporal dynamics, strong SOTA baselines.

---

## D003: Classification Schema
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: model, data

### Context
Original plan was binary (Happy vs Upset). Need to decide how to handle Neutral and Surprise expressions.

### Options Considered
| Option | Pros | Cons |
|--------|------|------|
| Binary only (exclude Neutral & Surprise) | Cleanest signal, simplest | Loses ~4K samples, less realistic |
| Binary + analyze excluded | Good for thesis uncertainty analysis | Same training limitation |
| **3-class (Happy/Upset/Neutral)** | More realistic, Neutral is common in practice, good sample balance | Slightly more complex than binary |
| Map Neutral to Upset | More Upset samples | Psychologically questionable |

### Decision
**3-class classification**: Happy / Upset / Neutral. Surprise excluded.
- Happy (RAF-DB label 4) -> class 0 (~4,772 samples)
- Upset (labels 2,3,5,6: Fear, Disgust, Sadness, Anger) -> class 1 (~3,685 samples)
- Neutral (label 7) -> class 2 (~3,020 samples)
- Surprise (label 1) -> excluded (~1,290 samples)

### Rationale
- Neutral is the most common expression in real-world scenarios; excluding it would limit practical applicability
- 3 classes still far simpler than 7, good stepping stone
- Class balance is reasonable (~41%/32%/26%)
- `num_classes` parameter in model makes scaling to 7+ trivial

---

## D004: Development Approach - Images First
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: infrastructure

### Context
Should image and video pipelines be developed in parallel or sequentially?

### Decision
**Images first** (RAF-DB), then video (DFEW) in a later phase.

### Rationale
- Get end-to-end pipeline working and validated before adding temporal complexity
- Image model serves as backbone for video model (transfer learning)
- Faster iteration cycles on images (no video decoding overhead)

---

## D005: Project Infrastructure
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: infrastructure

### Context
Choose framework, version control strategy, and development tooling.

### Decisions
| Component | Choice | Rationale |
|-----------|--------|-----------|
| Framework | PyTorch (plain, no Lightning) | Full control for thesis transparency, MPS compatible |
| Backbone library | `timm` | Largest pretrained model zoo, easy `forward_features()` API |
| Face detection | MTCNN (facenet-pytorch) default, MediaPipe fallback | Well-tested, good accuracy, works on Mac |
| Config system | Pydantic + YAML | Type safety, validation, IDE autocompletion |
| Git strategy | Feature branches per component | Isolation, clean history, code review via diffs |
| Augmentation | torchvision.transforms (+ albumentations if needed) | Standard, well-documented |
| Testing | pytest | Standard Python testing |
| Linting | ruff + mypy | Fast, comprehensive |

---

## D006: Model Architecture
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: model

### Context
Design a classification head that works for 3 classes and scales to 7+.

### Architecture
```
timm backbone (e.g., EfficientNet-B0, pretrained on ImageNet)
  -> Global Average Pooling
  -> Dropout(p)
  -> Linear(backbone_features, 128)
  -> ReLU
  -> Dropout(p)
  -> Linear(128, num_classes)  # num_classes=3 for Phase 1
```

### Options Considered for Backbone
| Backbone | Params | ImageNet Top-1 | FER Suitability |
|----------|--------|----------------|-----------------|
| **EfficientNet-B0** (default) | 5.3M | 77.1% | Good accuracy/speed tradeoff, works well on small datasets |
| ResNet-50 | 25.6M | 80.4% | Well-studied, many FER papers use it, heavier |
| MobileNetV3-Large | 5.4M | 75.2% | Fastest inference, good for deployment |
| ViT-Small | 22M | 79.9% | Strong on larger datasets, may overfit on RAF-DB |

### Decision
Start with **EfficientNet-B0**, benchmark against ResNet-50. The 128-dim projection layer stays constant across num_classes changes, making multi-class transition a config change only.

---

## D007: Agent Team Organization
**Date**: 2026-02-15 | **Status**: Accepted | **Tags**: infrastructure

### Context
Organize AI agent team for parallel development.

### Team Structure
| Agent | Branch | Scope |
|-------|--------|-------|
| Team Lead | main | Scaffolding, coordination, merges, README |
| Data Engineer | feature/data-pipeline | label_map, datasets, transforms, face detection, data tests |
| Model Engineer | feature/model-training | FERModel, trainer, callbacks, config loader, MPS utils |
| Eval & Docs | feature/evaluation-docs | metrics, visualizer, Grad-CAM, EDA notebook |

### Sequencing
- Data Engineer and Eval & Docs start in parallel
- Model Engineer starts after Data Engineer commits datamodule interface
- Team Lead merges branches sequentially: scaffolding -> data -> eval -> model

---

## Template for Future Decisions

```markdown
## DXXX: Title
**Date**: YYYY-MM-DD | **Status**: Accepted/Superseded/Deprecated | **Tags**: data/model/training/eval/infra

### Context
<What problem prompted this decision>

### Options Considered
| Option | Pros | Cons |
|--------|------|------|

### Decision
<What was chosen>

### Rationale
<Why>

### Trade-offs
- ...

### Outcome (fill after implementation)
<What actually happened, metrics, lessons learned>
```
