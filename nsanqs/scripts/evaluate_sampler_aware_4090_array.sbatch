#!/bin/bash
#SBATCH -J nsanqs-v731-eval
#SBATCH -p gpu4090_128
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=0-3%4
#SBATCH -o slurm-%x-%A_%a.out
#SBATCH -e slurm-%x-%A_%a.err

set -euo pipefail

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.23-stagewise-v7.3.1"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is unavailable}}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_DIR/results_sampler_aware_v731}"
EXPERIMENT_ID="${EXPERIMENT_ID:?Set the training EXPERIMENT_ID before sbatch}"
EVALUATION_SEEDS="${EVALUATION_SEEDS:-101,202,303}"
EVALUATION_CHAINS="${EVALUATION_CHAINS:-64}"
EVALUATION_WARMUP_SWEEPS="${EVALUATION_WARMUP_SWEEPS:-100}"
EVALUATION_DRAWS="${EVALUATION_DRAWS:-512}"
EVALUATION_SWEEPS_BETWEEN="${EVALUATION_SWEEPS_BETWEEN:-2}"
DIAGNOSTIC_ONLY="${DIAGNOSTIC_ONLY:-0}"
ABLATE_NSA_RESIDUAL="${ABLATE_NSA_RESIDUAL:-0}"
EXACT_LOCAL_ENERGY="${EXACT_LOCAL_ENERGY:-1}"
IMAGINARY_ENERGY_CONFIDENCE_SIGMA="${IMAGINARY_ENERGY_CONFIDENCE_SIGMA:-3.0}"
MAX_IMAGINARY_ENERGY_STANDARD_ERROR="${MAX_IMAGINARY_ENERGY_STANDARD_ERROR:-0.005}"
TRAINING_SEEDS=(42 123 456 789)

TASK_INDEX="${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array}"
if (( TASK_INDEX < 0 || TASK_INDEX >= ${#TRAINING_SEEDS[@]} )); then
  echo "invalid Slurm array index: $TASK_INDEX" >&2
  exit 2
fi
TRAINING_SEED="${TRAINING_SEEDS[$TASK_INDEX]}"

cd "$PROJECT_DIR"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  [[ -x "$PYTHON_BIN" ]] || { echo "PYTHON_BIN is not executable" >&2; exit 2; }
elif [[ -n "${NSANQS_CONDA_ENV_PREFIX:-}" ]]; then
  PYTHON_BIN="$NSANQS_CONDA_ENV_PREFIX/bin/python"
  [[ -x "$PYTHON_BIN" ]] || { echo "invalid NSANQS_CONDA_ENV_PREFIX" >&2; exit 2; }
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

ACTUAL_RELEASE="$("$PYTHON_BIN" -c 'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
if [[ "$ACTUAL_RELEASE" != "$EXPECTED_RELEASE" ]] || \
   ! grep -Fxq "$EXPECTED_RELEASE" nsanqs/RELEASE_ID.txt; then
  echo "release mismatch: expected=$EXPECTED_RELEASE actual=$ACTUAL_RELEASE" >&2
  exit 3
fi
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

RUN_OUTPUT="$RESULTS_ROOT/$EXPERIMENT_ID/seed-$TRAINING_SEED"
CHECKPOINT="${CHECKPOINT_PATH:-$RUN_OUTPUT/checkpoint.pt}"
TARGET_VARIANT="full_nsa"
if [[ "$ABLATE_NSA_RESIDUAL" == "1" ]]; then
  TARGET_VARIANT="nsa_residual_ablated"
  DIAGNOSTIC_ONLY=1
fi
if [[ "$DIAGNOSTIC_ONLY" == "1" ]]; then
  REPORT="$RUN_OUTPUT/diagnostic_frozen_evaluation_${TARGET_VARIANT}.json"
else
  REPORT="$RUN_OUTPUT/formal_frozen_evaluation.json"
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "training checkpoint not found: $CHECKPOINT" >&2
  exit 4
fi
CHECKPOINT_SEED="$("$PYTHON_BIN" -c 'import sys; from nsanqs.sampler_aware.checkpointing import load_sampler_checkpoint; print(int(load_sampler_checkpoint(sys.argv[1], map_location="cpu")["manifest"]["seed"]))' "$CHECKPOINT")"
if [[ "$CHECKPOINT_SEED" != "$TRAINING_SEED" ]]; then
  echo "checkpoint seed mismatch: array seed=$TRAINING_SEED checkpoint seed=$CHECKPOINT_SEED" >&2
  exit 4
fi

EVAL_ARGS=(
  "$CHECKPOINT"
  --device cuda
  --seeds "$EVALUATION_SEEDS"
  --chains "$EVALUATION_CHAINS"
  --warmup-sweeps "$EVALUATION_WARMUP_SWEEPS"
  --draws "$EVALUATION_DRAWS"
  --sweeps-between "$EVALUATION_SWEEPS_BETWEEN"
  --imaginary-energy-confidence-sigma "$IMAGINARY_ENERGY_CONFIDENCE_SIGMA"
  --max-imaginary-energy-standard-error "$MAX_IMAGINARY_ENERGY_STANDARD_ERROR"
  --output "$REPORT"
)
if [[ "$DIAGNOSTIC_ONLY" == "1" ]]; then
  EVAL_ARGS+=(--diagnostic-only)
fi
if [[ "$ABLATE_NSA_RESIDUAL" == "1" ]]; then
  EVAL_ARGS+=(--ablate-nsa-residual)
fi
if [[ "$EXACT_LOCAL_ENERGY" == "1" ]]; then
  EVAL_ARGS+=(--exact-local-energy)
fi
if [[ "$DIAGNOSTIC_ONLY" == "1" ]]; then
  EVALUATION_MODE="diagnostic_only"
else
  EVALUATION_MODE="formal_production"
fi
echo "frozen evaluation training_seed=$TRAINING_SEED mode=$EVALUATION_MODE target=$TARGET_VARIANT exact_local_energy=$EXACT_LOCAL_ENERGY start=$(date -Iseconds)"
srun "$PYTHON_BIN" -u -m nsanqs.tools.evaluate_frozen_sampler_aware "${EVAL_ARGS[@]}"
echo "frozen evaluation completed report=$REPORT end=$(date -Iseconds)"
