#!/bin/bash

set -euo pipefail

PROFILE="${1:-smoke}"
GPU_KIND="${2:-5090}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

case "$PROFILE" in
  smoke)
    DEFAULT_GPUS=1
    DEFAULT_TIME=00:30:00
    ;;
  quick)
    DEFAULT_GPUS=1
    DEFAULT_TIME=02:00:00
    ;;
  distributed)
    DEFAULT_GPUS=2
    DEFAULT_TIME=03:00:00
    ;;
  evidence)
    DEFAULT_GPUS=1
    DEFAULT_TIME=24:00:00
    ;;
  *)
    echo "unknown profile: $PROFILE (use smoke|quick|distributed|evidence)" >&2
    exit 2
    ;;
esac

case "$GPU_KIND" in
  5090)
    PARTITION=P107-RTX5090
    GRES_MODEL=5090
    ;;
  A100|a100)
    GPU_KIND=A100
    PARTITION=P107-A100
    GRES_MODEL=A100
    ;;
  *)
    echo "unknown GPU kind: $GPU_KIND (use 5090 or A100)" >&2
    exit 2
    ;;
esac

GPUS="${NSANQS_GPUS:-$DEFAULT_GPUS}"
CPUS_PER_GPU="${NSANQS_CPUS_PER_GPU:-8}"
CPUS=$((GPUS * CPUS_PER_GPU))
MEMORY="${NSANQS_MEMORY:-$((GPUS * 64))G}"
TIME_LIMIT="${NSANQS_TIME_LIMIT:-$DEFAULT_TIME}"
RUN_ID="${NSANQS_RUN_ID:-107-${PROFILE}-$(date +%Y%m%d-%H%M%S)}"

if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "NSANQS_RUN_ID may contain only letters, numbers, dot, underscore and dash" >&2
  exit 2
fi
if [[ ! "$GPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "NSANQS_GPUS must be a positive integer" >&2
  exit 2
fi
if [[ "$PROFILE" == distributed && "$GPUS" -lt 2 ]]; then
  echo "distributed profile requires at least two GPUs" >&2
  exit 2
fi
if [[ "$PROFILE" != distributed && "$GPUS" -ne 1 ]]; then
  echo "$PROFILE profile is qualified only for one GPU; use distributed for multi-GPU" >&2
  exit 2
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  [[ -x "$PYTHON_BIN" ]] || {
    echo "PYTHON_BIN is not executable: $PYTHON_BIN" >&2
    exit 2
  }
elif [[ -x "$PROJECT_DIR/.env/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_DIR/.env/bin/python"
else
  echo "set PYTHON_BIN or create $PROJECT_DIR/.env" >&2
  exit 2
fi

mkdir -p "$PROJECT_DIR/logs_107" "$PROJECT_DIR/results_107"

echo "profile=$PROFILE gpu=$GPU_KIND gpus=$GPUS partition=$PARTITION run_id=$RUN_ID"
sbatch --parsable \
  --job-name="nsanqs-107-${PROFILE}" \
  --partition="$PARTITION" \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task="$CPUS" \
  --gres="gpu:${GRES_MODEL}:${GPUS}" \
  --mem="$MEMORY" \
  --time="$TIME_LIMIT" \
  --signal=B:USR1@180 \
  --output="$PROJECT_DIR/logs_107/%x-%j.out" \
  --error="$PROJECT_DIR/logs_107/%x-%j.err" \
  --export="ALL,PROJECT_DIR=$PROJECT_DIR,PYTHON_BIN=$PYTHON_BIN,NSANQS_PROFILE=$PROFILE,NSANQS_GPUS=$GPUS,NSANQS_RUN_ID=$RUN_ID" \
  "$SCRIPT_DIR/run_107.sbatch"

