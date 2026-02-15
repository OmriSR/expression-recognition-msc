# 003 - Neutral/Surprise Handling in 3-Class Setup

**Date**: 2026-02-15
**Status**: Accepted
**Tags**: data, model, classification-schema

---

## Context

The original thesis framing was a binary classifier (Happy vs Upset).  RAF-DB
provides 7 emotion labels.  When moving to a 3-class setup we must decide how
to handle the two "ambiguous" labels:

- **Neutral** (label 7) – ~3,020 samples in RAF-DB train+test.
- **Surprise** (label 1) – ~1,290 samples in RAF-DB train+test.

Both emotions sit on the boundary of the Happy/Upset spectrum and cannot be
cleanly mapped to either without introducing label noise.

---

## Options Considered

| Option                          | Pros                                                      | Cons                                                      |
|---------------------------------|-----------------------------------------------------------|-----------------------------------------------------------|
| Binary only (drop both)         | Cleanest signal; smallest class confusion               | Loses ~4,300 samples; less realistic deployment scenario  |
| Include both as separate classes| Maximises data usage; 5-class setup                      | Surprise is rare and ambiguous; hurts UAR                 |
| **Include Neutral, exclude Surprise** | Realistic; Neutral is common in real scenarios; good balance | Surprise samples wasted (~1,290)                |
| Map Neutral -> Upset            | Larger Upset pool                                         | Psychologically inaccurate; introduces label noise        |
| Map Surprise -> Happy           | Larger Happy pool                                         | Surprise and Happy are physiologically distinct           |

---

## Decision

**Include Neutral as a 3rd class; exclude Surprise entirely.**

Final 3-class schema:

| Class    | RAF-DB label(s) | Approx. samples (train+test) |
|----------|-----------------|------------------------------|
| happy    | 4 (Happiness)   | ~4,772                       |
| upset    | 2, 3, 5, 6 (Fear, Disgust, Sadness, Anger) | ~3,685 |
| neutral  | 7 (Neutral)     | ~3,020                       |
| *(excluded)* | 1 (Surprise) | ~1,290 (not used)         |

---

## Rationale

### Include Neutral

- Neutral is the most common expression in real-world interaction data.  A
  classifier that cannot handle neutral faces would have limited practical
  applicability.
- The ~3,020 Neutral samples provide a well-balanced 3rd class (~26% of total
  after exclusion), avoiding the need for heavy oversampling.
- Clinically, the ability to detect the *absence* of an emotional expression
  (neutral state) is as important as detecting its presence.

### Exclude Surprise

- Surprise is visually overlapping with both positive (sudden happiness) and
  negative (shock, fear) valence expressions.  Multiple annotation studies
  report lower inter-rater agreement for Surprise than for the other six
  basic emotions.
- Adding Surprise would increase class confusion without a clear clinical
  motivation for this thesis.
- The ~1,290 samples are not enough to form a well-represented class relative
  to the others; the model would likely underperform on it, hurting UAR.

---

## Trade-offs

- Excluding 1,290 Surprise samples means a slight reduction in overall dataset
  size.  This is accepted in exchange for cleaner class boundaries.
- The 3-class setup is a deliberate stepping stone.  The `num_classes` config
  parameter makes scaling to 7 classes a one-line change when and if needed.

---

## Outcome

*(Fill in after training: report UAR per class and note whether the Neutral
class is well-separated from Happy/Upset in the embedding space.)*
