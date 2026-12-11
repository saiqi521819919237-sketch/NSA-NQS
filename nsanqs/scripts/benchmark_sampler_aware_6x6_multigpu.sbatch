#!/bin/bash
#SBATCH -J nsanqs-mg-6x6-bench
#SBATCH -p gpu4090_128
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err

set -euo pipefail
umask 077

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev3"
EXPECTED_SOURCE_SHA256="${EXPECTED_SOURCE_SHA256:?Set EXPECTED_SOURCE_SHA256 to the reviewed development source hash}"
PROJECT_DIR="${PROJECT_DIR:?Set PROJECT_DIR to the uploaded development tree}"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the verified nsanqs environment}"
GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
GLOBAL_CHAINS="${GLOBAL_CHAINS:-64}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MEASURED_STEPS="${MEASURED_STEPS:-20}"
JOB_TOKEN="${SLURM_JOB_ID:-manual-$$}"
OUTPUT_BASE="$PROJECT_DIR/.runtime/multigpu-6x6-benchmarks"
OUTPUT_ROOT="${OUTPUT_ROOT:-$OUTPUT_BASE/$JOB_TOKEN}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE
unset GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_RUN_ID

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

case "$GPUS_PER_NODE" in
  1|2|4|8) ;;
  *) fatal "GPUS_PER_NODE must be one of 1,2,4,8" ;;
esac
(( GLOBAL_CHAINS % GPUS_PER_NODE == 0 )) || \
  fatal "GLOBAL_CHAINS must be divisible by GPUS_PER_NODE"
(( GLOBAL_BATCH_SIZE % GPUS_PER_NODE == 0 )) || \
  fatal "GLOBAL_BATCH_SIZE must be divisible by GPUS_PER_NODE"
(( MEASURED_STEPS > 0 && MEASURED_STEPS <= 50 )) || \
  fatal "MEASURED_STEPS must lie in [1, 50] for the short benchmark"
[[ -d "$PROJECT_DIR" ]] || fatal "PROJECT_DIR does not exist: $PROJECT_DIR"
[[ -x "$PYTHON_BIN" ]] || fatal "PYTHON_BIN is not executable: $PYTHON_BIN"
CANON_PROJECT_DIR="$("$PYTHON_BIN" -c \
  'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve(strict=False))' \
  "$PROJECT_DIR")"
CANON_OUTPUT_BASE="$("$PYTHON_BIN" -c \
  'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve(strict=False))' \
  "$OUTPUT_BASE")"
CANON_OUTPUT_ROOT="$("$PYTHON_BIN" -c \
  'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve(strict=False))' \
  "$OUTPUT_ROOT")"
case "$CANON_OUTPUT_BASE" in
  "$CANON_PROJECT_DIR/.runtime"/*) ;;
  *) fatal "resolved output base escapes the development .runtime directory" ;;
esac
PROJECT_DIR="$CANON_PROJECT_DIR"
OUTPUT_BASE="$CANON_OUTPUT_BASE"
OUTPUT_ROOT="$CANON_OUTPUT_ROOT"
[[ ! -e "$OUTPUT_ROOT" ]] || \
  fatal "refusing to reuse an existing benchmark output: $OUTPUT_ROOT"
case "$OUTPUT_ROOT" in
  "$OUTPUT_BASE"/*) ;;
  *) fatal "OUTPUT_ROOT must stay below $OUTPUT_BASE" ;;
esac

cd "$PROJECT_DIR"
ACTUAL_RELEASE="$("$PYTHON_BIN" -c \
  'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
[[ "$ACTUAL_RELEASE" == "$EXPECTED_RELEASE" ]] || \
  fatal "release mismatch: expected=$EXPECTED_RELEASE actual=$ACTUAL_RELEASE"
grep -Fxq "$EXPECTED_RELEASE" nsanqs/RELEASE_ID.txt || \
  fatal "RELEASE_ID.txt does not match the development release"

INITIAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$INITIAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] || \
  fatal "reviewed source hash mismatch: expected=$EXPECTED_SOURCE_SHA256 actual=$INITIAL_SOURCE_SHA256"
VISIBLE_GPUS="$(srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task=1 \
  "$PYTHON_BIN" -c \
  'import torch; print(torch.cuda.device_count())')"
[[ "$VISIBLE_GPUS" == "$GPUS_PER_NODE" ]] || \
  fatal "requested $GPUS_PER_NODE GPUs but found $VISIBLE_GPUS visible devices"

mkdir -p "$OUTPUT_ROOT" "$OUTPUT_ROOT/tmp"
export PYTHONUNBUFFERED=1
ALLOCATED_CPUS="${SLURM_CPUS_PER_TASK:-16}"
THREADS_PER_RANK=$(( ALLOCATED_CPUS / GPUS_PER_NODE ))
(( THREADS_PER_RANK > 0 )) || THREADS_PER_RANK=1
export OMP_NUM_THREADS="$THREADS_PER_RANK"
export MKL_NUM_THREADS="$THREADS_PER_RANK"
export OPENBLAS_NUM_THREADS="$THREADS_PER_RANK"
export NUMEXPR_NUM_THREADS="$THREADS_PER_RANK"
export TMPDIR="$OUTPUT_ROOT/tmp"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

echo "MULTIGPU_6X6_BENCHMARK_START release=$ACTUAL_RELEASE source=$INITIAL_SOURCE_SHA256 gpus=$GPUS_PER_NODE"
srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task="$ALLOCATED_CPUS" \
  "$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc-per-node="$GPUS_PER_NODE" \
  --max-restarts=0 \
  -m nsanqs.tools.benchmark_sampler_aware_multigpu_training \
  --lx 6 --ly 6 \
  --U 4.0 --t 1.0 --t-prime 0.0 \
  --n-up 18 --n-down 18 \
  --seed 42 \
  --global-chains "$GLOBAL_CHAINS" \
  --global-batch-size "$GLOBAL_BATCH_SIZE" \
  --steps "$MEASURED_STEPS" \
  --stage 3 \
  --warmup 10 \
  --embed-dim 64 \
  --heads 4 \
  --nsa-layers 2 \
  --rank 8 \
  --selected-blocks 2 \
  --residual-samples 32 \
  --threads-per-rank "$THREADS_PER_RANK" \
  --distributed-timeout-seconds 300 \
  --output-json "$OUTPUT_ROOT/benchmark-6x6-${GPUS_PER_NODE}gpu.json"

"$PYTHON_BIN" -c '
import json
import sys
from pathlib import Path
report = json.loads(
    Path(sys.argv[1]).read_text(encoding="utf-8"),
    parse_constant=lambda value: (_ for _ in ()).throw(
        ValueError(f"non-finite JSON constant: {value}")
    ),
)
assert report["status"] == "multigpu_benchmark_pass"
assert report["formal_training"] is False
assert report["distributed"]["world_size"] == int(sys.argv[2])
assert report["distributed"]["global_chains"] == int(sys.argv[3])
assert report["distributed"]["global_batch_size"] == int(sys.argv[4])
' "$OUTPUT_ROOT/benchmark-6x6-${GPUS_PER_NODE}gpu.json" \
  "$GPUS_PER_NODE" "$GLOBAL_CHAINS" "$GLOBAL_BATCH_SIZE"

FINAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$INITIAL_SOURCE_SHA256" ]] || \
  fatal "source tree changed during the benchmark"

echo "MULTIGPU_6X6_BENCHMARK_PASS release=$ACTUAL_RELEASE source=$FINAL_SOURCE_SHA256 output=$OUTPUT_ROOT"
