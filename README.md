# Active-Matter JEPA Anti-Collapse Project

This repository starts with a modular reproduction of the convolutional JEPA +
VICReg baseline. Experiment entry points assemble reusable components from
`src/`; the training loop does not contain loss- or architecture-specific
branches.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `THE_WELL_DATA_DIR` to the directory containing `active_matter/`, or pass
that folder directly with `--data`.

## Train the baseline

```bash
python train_baseline.py --data /scratch/$USER/data/active_matter
```

Overrides are accepted as trailing dot-list arguments:

```bash
python train_baseline.py --data /path/to/active_matter train.num_epochs=1
```

## Export and score frozen embeddings

```bash
python -m src.evaluation.extract_embeddings \
  /path/to/checkpoint.pt \
  --data /path/to/active_matter \
  --output baseline_embeddings.npz

python score.py --data /path/to/active_matter baseline_embeddings.npz
```

The course-provided `score.py` and `train_activematter_fall26.yaml` are kept
unchanged.

## Reference implementation

The baseline architecture and objective are behavior-preserving adaptations of
the public code accompanying *Representation Learning for Spatiotemporal
Physical Systems*:

https://github.com/helenqu/physical-representation-learning

Reference commit inspected during the initial implementation:
`bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`.
