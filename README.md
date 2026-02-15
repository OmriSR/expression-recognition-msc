# Face Expression Recognition (FER) — MSc Thesis

3-class (Happy / Upset / Neutral) face expression recognition on RAF-DB.

## Setup

```bash
pip install -e ".[dev]"
```

## Usage

```bash
# Preprocess RAF-DB (after manual download)
python scripts/preprocess_rafdb.py --config configs/data/rafdb_binary.yaml

# Train
python scripts/train.py --config configs/training/binary_phase1.yaml

# Evaluate
python scripts/evaluate.py --checkpoint experiments/runs/<run>/best.pt
```

## Project Structure

See `configs/` for YAML configuration, `src/fer/` for source code, `tests/` for tests.
