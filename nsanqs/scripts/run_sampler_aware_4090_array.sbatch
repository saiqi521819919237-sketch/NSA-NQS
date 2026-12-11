#!/bin/bash
#SBATCH -J nsanqs-v731-4x4
#SBATCH -p gpu4090_128
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH --array=0-3%4
#SBATCH --signal=USR1@180
#SBATCH --requeue
#SBATCH -o slurm-%x-%A_%a.out
#SBATCH -e slurm-%x-%A_%a.err

set -euo pipefail

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.23-stagewise-v7.3.1"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is unavailable}}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_DIR/results_sampler_aware_v731}"
EXPERIMENT_ID="${EXPERIMENT_ID:?Set a stable EXPERIMENT_ID before sbatch}"
STEPS="${STEPS:-1200}"
STAGE3_MIN_STEPS="${STAGE3_MIN_STEPS:-200}"
MAX_STEPS="${MAX_STEPS:-$((STEPS + STAGE3_MIN_STEPS))}"
CHAINS="${CHAINS:-64}"
BATCH_SIZE="${BATCH_SIZE:-64}"
RESIDUAL_SAMPLES="${RESIDUAL_SAMPLES:-32}"
AUTO_REQUEUE="${AUTO_REQUEUE:-1}"
EXACT_LOCAL_ENERGY="${EXACT_LOCAL_ENERGY:-1}"
STAGE2_PAIRED_EVIDENCE="${STAGE2_PAIRED_EVIDENCE:-}"
STAGE2_FULL_REPORT="${STAGE2_FULL_REPORT:-}"
STAGE2_ABLATED_REPORT="${STAGE2_ABLATED_REPORT:-}"
SEEDS=(42 123 456 789)

TASK_INDEX="${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array}"
if (( TASK_INDEX < 0 || TASK_INDEX >= ${#SEEDS[@]} )); then
  echo "invalid Slurm array index: $TASK_INDEX" >&2
  exit 2
fi
SEED="${SEEDS[$TASK_INDEX]}"

cd "$PROJECT_DIR"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "PYTHON_BIN is not executable: $PYTHON_BIN" >&2
    exit 2
  fi
elif [[ -n "${NSANQS_CONDA_ENV_PREFIX:-}" ]]; then
  PYTHON_BIN="$NSANQS_CONDA_ENV_PREFIX/bin/python"
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "NSANQS_CONDA_ENV_PREFIX has no executable bin/python" >&2
    exit 2
  fi
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  PYTHON_BIN="$CONDA_PREFIX/bin/python"
elif command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${NSANQS_CONDA_ENV_NAME:-nsanqs}"
  PYTHON_BIN="$(command -v python)"
else
  echo "no verified Python environment; set PYTHON_BIN or NSANQS_CONDA_ENV_PREFIX" >&2
  exit 2
fi
"$PYTHON_BIN" -c 'import torch; print(f"python_ok torch={torch.__version__} cuda={torch.version.cuda}")'
ACTUAL_RELEASE="$("$PYTHON_BIN" -c 'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
if [[ "$ACTUAL_RELEASE" != "$EXPECTED_RELEASE" ]]; then
  echo "refusing mismatched source release: expected=$EXPECTED_RELEASE actual=$ACTUAL_RELEASE" >&2
  exit 3
fi
if ! grep -Fxq "$EXPECTED_RELEASE" nsanqs/RELEASE_ID.txt; then
  echo "release marker is absent or inconsistent; do not run this source tree" >&2
  exit 3
fi

mkdir -p "$RESULTS_ROOT" "$PROJECT_DIR/.runtime/preflight-v731" "$PROJECT_DIR/.runtime/tmp-v731"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export TMPDIR="$PROJECT_DIR/.runtime/tmp-v731"

RUN_OUTPUT="$RESULTS_ROOT/$EXPERIMENT_ID/seed-$SEED"
LOCAL_CHECKPOINT="$RUN_OUTPUT/checkpoint.pt"
EXTERNAL_RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
USING_EXTERNAL_RESUME=0
if [[ -n "$EXTERNAL_RESUME_CHECKPOINT" ]]; then
  CHECKPOINT="$EXTERNAL_RESUME_CHECKPOINT"
  USING_EXTERNAL_RESUME=1
  if [[ -f "$LOCAL_CHECKPOINT" ]]; then
    LOCAL_STAGE="$("$PYTHON_BIN" -c 'import sys; from nsanqs.sampler_aware.checkpointing import load_sampler_checkpoint; print(int(load_sampler_checkpoint(sys.argv[1], map_location="cpu").get("training_state", {}).get("current_stage", 0)))' "$LOCAL_CHECKPOINT")"
    if (( LOCAL_STAGE >= 3 )); then
      CHECKPOINT="$LOCAL_CHECKPOINT"
      USING_EXTERNAL_RESUME=0
    fi
  fi
elif [[ -f "$LOCAL_CHECKPOINT" ]]; then
  CHECKPOINT="$LOCAL_CHECKPOINT"
else
  CHECKPOINT="$LOCAL_CHECKPOINT"
fi
PREFLIGHT_REPORT="$PROJECT_DIR/.runtime/preflight-v731/${SLURM_ARRAY_JOB_ID}-${TASK_INDEX}.json"

echo "release=$ACTUAL_RELEASE job=$SLURM_JOB_ID task=$TASK_INDEX seed=$SEED host=$(hostname) start=$(date -Iseconds)"
"$PYTHON_BIN" -u -m nsanqs.preflight_sampler_aware \
  --device cuda \
  --output "$PREFLIGHT_REPORT"

TRAIN_ARGS=(
  --steps "$STEPS"
  --max-steps "$MAX_STEPS"
  --stage3-min-steps "$STAGE3_MIN_STEPS"
  --threads "$SLURM_CPUS_PER_TASK"
  --device cuda
  --checkpoint-every 25
  --output-dir "$RUN_OUTPUT"
  --preflight-report "$PREFLIGHT_REPORT"
)
if [[ "$EXACT_LOCAL_ENERGY" == "1" ]]; then
  TRAIN_ARGS+=(--exact-local-energy)
fi
if [[ -f "$CHECKPOINT" ]]; then
  CHECKPOINT_SEED="$("$PYTHON_BIN" -c 'import sys; from nsanqs.sampler_aware.checkpointing import load_sampler_checkpoint; print(int(load_sampler_checkpoint(sys.argv[1], map_location="cpu")["manifest"]["seed"]))' "$CHECKPOINT")"
  if [[ "$CHECKPOINT_SEED" != "$SEED" ]]; then
    echo "checkpoint seed mismatch: array seed=$SEED checkpoint seed=$CHECKPOINT_SEED" >&2
    exit 4
  fi
  TRAIN_ARGS+=(--resume "$CHECKPOINT")
  if [[ -n "$STAGE2_PAIRED_EVIDENCE" && "$USING_EXTERNAL_RESUME" == "1" ]]; then
    for EVIDENCE_INPUT in \
      "$STAGE2_PAIRED_EVIDENCE" \
      "$STAGE2_FULL_REPORT" \
      "$STAGE2_ABLATED_REPORT"; do
      [[ -n "$EVIDENCE_INPUT" && -f "$EVIDENCE_INPUT" ]] || {
        echo "paired Stage-2 evidence input is missing: $EVIDENCE_INPUT" >&2
        exit 4
      }
    done
    TRAIN_ARGS+=(
      --stage2-paired-evidence "$STAGE2_PAIRED_EVIDENCE"
      --stage2-full-report "$STAGE2_FULL_REPORT"
      --stage2-ablated-report "$STAGE2_ABLATED_REPORT"
    )
  elif [[ -n "$STAGE2_FULL_REPORT" || -n "$STAGE2_ABLATED_REPORT" ]] && \
       [[ -z "$STAGE2_PAIRED_EVIDENCE" ]]; then
    echo "full/ablated reports require STAGE2_PAIRED_EVIDENCE" >&2
    exit 4
  elif [[ -n "$STAGE2_PAIRED_EVIDENCE" ]]; then
    echo "continuing local checkpoint; paired evidence is not reapplied"
  fi
  echo "resuming seed=$SEED from $CHECKPOINT nominal_steps=$STEPS stage2_gate_deadline=$MAX_STEPS absolute_loop_ceiling=$((MAX_STEPS + STAGE3_MIN_STEPS))"
else
  TRAIN_ARGS+=(
    --lx 4 --ly 4
    --seed "$SEED"
    --chains "$CHAINS"
    --batch-size "$BATCH_SIZE"
    --residual-samples "$RESIDUAL_SAMPLES"
  )
  echo "starting seed=$SEED chains=$CHAINS batch=$BATCH_SIZE nominal_steps=$STEPS stage2_gate_deadline=$MAX_STEPS stage3_budget=$STAGE3_MIN_STEPS absolute_loop_ceiling=$((MAX_STEPS + STAGE3_MIN_STEPS)) exact_local_energy=$EXACT_LOCAL_ENERGY"
fi

set +e
srun "$PYTHON_BIN" -u -m nsanqs.train_sampler_aware "${TRAIN_ARGS[@]}"
TRAIN_STATUS=$?
set -e

if [[ "$TRAIN_STATUS" -eq 99 ]]; then
  echo "safe checkpoint written after scheduler signal: $LOCAL_CHECKPOINT"
  if [[ "$AUTO_REQUEUE" == "1" ]]; then
    echo "requeueing job $SLURM_JOB_ID for automatic resume"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  exit 99
fi
if [[ "$TRAIN_STATUS" -ne 0 ]]; then
  echo "training failed with exit status $TRAIN_STATUS" >&2
  exit "$TRAIN_STATUS"
fi
echo "completed release=$ACTUAL_RELEASE seed=$SEED end=$(date -Iseconds) output=$RUN_OUTPUT"
