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

## HPC workflow

Open an Open OnDemand CPU session, then enter the project directory:

```bash
cd "/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
pwd
mkdir -p logs
```

Create and activate the environment. The OOD CPU environment may not have
`uv`, so these commands use Python's built-in `venv` and `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optionally run the CPU test suite before requesting a GPU:

```bash
python -m pytest -q
```

The expected result is `6 passed`. These tests use synthetic data and do not
train the model or consume GPU hours.

### Download the active-matter dataset

Check scratch capacity and install the current Hugging Face CLI:

```bash
df -h "/scratch/$USER"
python -m pip install -U huggingface_hub
```

Download the exact dataset named in the project brief. Keeping it under an
`active_matter` directory gives the layout expected by the loader and scorer:

```bash
mkdir -p "/scratch/$USER/data/active_matter"
export HF_HOME="/scratch/$USER/.cache/huggingface"

hf download polymathic-ai/active_matter \
  --repo-type dataset \
  --local-dir "/scratch/$USER/data/active_matter"
```

Verify that all three splits contain HDF5 files and that the download has the
expected total size:

```bash
bash -c 'set -euo pipefail
ROOT="/scratch/$USER/data/active_matter"
fail() { echo "NOT READY: $1" >&2; exit 1; }

for SPLIT in train valid test; do
  DIR="$ROOT/data/$SPLIT"
  [[ -d "$DIR" ]] || fail "missing $DIR"
  find "$DIR" -type f \( -name "*.h5" -o -name "*.hdf5" \) \
    -print -quit | grep -q . || fail "no HDF5 files in $DIR"
done

SIZE_KB=$(du -sk "$ROOT" | awk "{print \$1}")
[[ "$SIZE_KB" -ge 50000000 ]] || fail "dataset is too small: ${SIZE_KB} KB"

COUNT=$(find "$ROOT/data" -type f \
  \( -name "*.h5" -o -name "*.hdf5" \) | wc -l)
echo "ALL GOOD: active_matter is complete"
echo "HDF5 files: $COUNT"
du -sh "$ROOT"
'
```

Submit the bounded A100 test from the same CPU session:

```bash
bash hpc/submit_smoke.sh
```

After its log and checkpoint are verified, submit the complete baseline:

```bash
bash hpc/submit_train.sh
```

## Reference implementation

The baseline architecture and objective are behavior-preserving adaptations of
the public code accompanying *Representation Learning for Spatiotemporal
Physical Systems*:

https://github.com/helenqu/physical-representation-learning

Reference commit inspected during the initial implementation:
`bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`.
