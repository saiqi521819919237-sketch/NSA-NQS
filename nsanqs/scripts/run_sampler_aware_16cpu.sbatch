#!/bin/bash
#SBATCH -J nsa-sampler-aware
#SBATCH -p Students
#SBATCH --qos=qos_stu_cpu_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH --signal=USR1@180
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err

set -euo pipefail

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.23-stagewise-v7.3.1"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is unavailable}}"
cd "$PROJECT_DIR"
mkdir -p logs .runtime/tmp .runtime/preflight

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
"$PYTHON_BIN" -c 'import torch; print(f"python_ok torch={torch.__version__}")'

ACTUAL_RELEASE="$("$PYTHON_BIN" -c 'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
if [[ "$ACTUAL_RELEASE" != "$EXPECTED_RELEASE" ]] || \
   ! grep -Fxq "$EXPECTED_RELEASE" nsanqs/RELEASE_ID.txt; then
  echo "refusing mismatched source release: expected=$EXPECTED_RELEASE actual=$ACTUAL_RELEASE" >&2
  exit 3
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export TMPDIR="$PROJECT_DIR/.runtime/tmp"

echo "job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date -Iseconds)"
PREFLIGHT_REPORT=".runtime/preflight/preflight-${SLURM_JOB_ID}.json"
RUN_OUTPUT="results_sampler_aware_${SLURM_JOB_ID}"
"$PYTHON_BIN" -u -m nsanqs.preflight_sampler_aware --device cpu --output "$PREFLIGHT_REPORT"
set +e
srun --cpu-bind=cores "$PYTHON_BIN" -u -m nsanqs.train_sampler_aware \
  --lx 4 --ly 4 \
  --steps 1200 \
  --max-steps 1400 \
  --stage3-min-steps 200 \
  --chains 64 \
  --batch-size 64 \
  --rank 8 \
  --residual-samples 32 \
  --exact-local-energy \
  --threads "$SLURM_CPUS_PER_TASK" \
  --device cpu \
  --checkpoint-every 25 \
  --preflight-report "$PREFLIGHT_REPORT" \
  --output-dir "$RUN_OUTPUT"
TRAIN_STATUS=$?
set -e
if [ "$TRAIN_STATUS" -eq 99 ]; then
  echo "safe checkpoint written after scheduler signal; resume from ${RUN_OUTPUT}/checkpoint.pt"
  exit 99
fi
if [ "$TRAIN_STATUS" -ne 0 ]; then
  echo "training failed with exit status $TRAIN_STATUS"
  exit "$TRAIN_STATUS"
fi
echo "end=$(date -Iseconds)"
