#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

cd "$PROJECT_DIR"
mkdir -p logs
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing $PYTHON. Run hpc/setup_cpu.sh from the OOD CPU session first." >&2
    exit 1
fi

JOB_ID=$(sbatch --parsable \
  --job-name=jepa-vicreg \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time=24:00:00 \
  --requeue \
  --open-mode=append \
  --chdir="$PROJECT_DIR" \
  --output="logs/jepa_vicreg_%j.out" \
  --error="logs/jepa_vicreg_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    CHECKPOINT_DIR=\"$PROJECT_DIR/checkpoints/noise-std-1.0\"
    LATEST=\"\"
    if [[ -f \"\$CHECKPOINT_DIR/best.pt\" ]]; then
      LATEST=\"\$CHECKPOINT_DIR/best.pt\"
    elif [[ -d \"\$CHECKPOINT_DIR\" ]]; then
      LATEST=\$(find \"\$CHECKPOINT_DIR\" -maxdepth 1 -name 'epoch-*.pt' -print | sort | tail -1)
    fi
    RESUME_ARGS=()
    if [[ -n \"\$LATEST\" ]]; then
      echo \"Resuming from \$LATEST\"
      RESUME_ARGS=(--resume \"\$LATEST\")
    fi

    \"$PYTHON\" train_baseline.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\"
  ")

echo "Submitted full baseline: $JOB_ID"
echo "Follow it with: tail -f $PROJECT_DIR/logs/jepa_vicreg_${JOB_ID}.out"
