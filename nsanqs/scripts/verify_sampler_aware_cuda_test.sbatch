#!/bin/bash
#SBATCH -J nsanqs-v731-check
#SBATCH -p test
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o v731_cuda_preflight_%j.out
#SBATCH -e v731_cuda_preflight_%j.err

set -euo pipefail

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.23-stagewise-v7.3.1"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is unavailable}}"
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

mkdir -p .runtime/preflight-v731 .runtime/tmp-v731
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export TMPDIR="$PROJECT_DIR/.runtime/tmp-v731"

"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
REPORT=".runtime/preflight-v731/cuda-test-${SLURM_JOB_ID}.json"
"$PYTHON_BIN" -u -m nsanqs.preflight_sampler_aware --device cuda --output "$REPORT"
"$PYTHON_BIN" - "$REPORT" "$EXPECTED_RELEASE" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["status"] == "PASS", report
assert report["release_id"] == sys.argv[2], report
print(
    "CUDA_PREFLIGHT_PASS",
    f"release={report['release_id']}",
    f"source_sha256={report['code_sha256']}",
)
PY
