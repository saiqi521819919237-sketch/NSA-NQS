#!/bin/bash
#SBATCH -J nsanqs-mg-dev-test
#SBATCH -p test
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err

set -euo pipefail
umask 077

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev2"
EXPECTED_SOURCE_SHA256="${EXPECTED_SOURCE_SHA256:?Set EXPECTED_SOURCE_SHA256 to the reviewed development source hash}"
PROJECT_DIR="${PROJECT_DIR:?Set PROJECT_DIR to the uploaded development tree}"
PYTHON_BIN="${PYTHON_BIN:?Set PYTHON_BIN to the verified nsanqs environment}"
GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
JOB_TOKEN="${SLURM_JOB_ID:-manual-$$}"
OUTPUT_BASE="$PROJECT_DIR/.runtime/multigpu-dev-tests"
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

[[ "$GPUS_PER_NODE" == "2" ]] || \
  fatal "the first contract test is fixed to exactly two GPUs"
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
  fatal "refusing to reuse an existing test output: $OUTPUT_ROOT"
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
  fatal "expected $GPUS_PER_NODE visible GPUs, found $VISIBLE_GPUS"

mkdir -p "$OUTPUT_ROOT" "$OUTPUT_ROOT/tmp"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TMPDIR="$OUTPUT_ROOT/tmp"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

TORCHRUN=(
  "$PYTHON_BIN" -m torch.distributed.run
  --standalone
  --nnodes=1
  --nproc-per-node="$GPUS_PER_NODE"
  --max-restarts=0
)

echo "MULTIGPU_CONTRACT_START release=$ACTUAL_RELEASE source=$INITIAL_SOURCE_SHA256"
srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  "$PYTHON_BIN" -m nsanqs.tools.verify_sampler_aware_distributed

echo "MULTIGPU_2X2_STEP_START"
srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  "${TORCHRUN[@]}" \
  -m nsanqs.tools.benchmark_sampler_aware_multigpu_training \
  --lx 2 --ly 2 \
  --global-chains 8 \
  --global-batch-size 8 \
  --steps 2 \
  --stage 3 \
  --warmup 1 \
  --embed-dim 16 \
  --nsa-layers 1 \
  --rank 2 \
  --selected-blocks 1 \
  --residual-samples 4 \
  --exact-local-energy \
  --threads-per-rank 2 \
  --distributed-timeout-seconds 120 \
  --output-json "$OUTPUT_ROOT/benchmark-2x2-two-gpu.json"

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
assert report["distributed"]["world_size"] == 2
assert report["experimental_contract"]["checkpoint_resume_supported"] is False
assert report["experimental_contract"]["stage_gate_supported"] is False
assert report["experimental_contract"]["qualification_supported"] is False
assert report["optimization_qualified"] is False
assert report["production_qualified"] is False
' "$OUTPUT_ROOT/benchmark-2x2-two-gpu.json"

FINAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$INITIAL_SOURCE_SHA256" ]] || \
  fatal "source tree changed during the distributed contract test"

echo "MULTIGPU_CONTRACT_PASS release=$ACTUAL_RELEASE source=$FINAL_SOURCE_SHA256 output=$OUTPUT_ROOT"
