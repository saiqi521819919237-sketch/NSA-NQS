#!/bin/bash
#SBATCH -J nsanqs-formal-mg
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

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev3"
EXPECTED_SOURCE_SHA256="${EXPECTED_SOURCE_SHA256:?Set the reviewed source hash}"
PROJECT_DIR="${PROJECT_DIR:?Set the isolated development tree}"
PYTHON_BIN="${PYTHON_BIN:?Set the verified nsanqs Python}"
JOB_TOKEN="${SLURM_JOB_ID:-manual-$$}"
OUTPUT_BASE="$PROJECT_DIR/.runtime/formal-multigpu-tests"
OUTPUT_ROOT="$OUTPUT_BASE/$JOB_TOKEN"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE
unset GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_RUN_ID

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

[[ -d "$PROJECT_DIR" ]] || fatal "PROJECT_DIR does not exist"
[[ -x "$PYTHON_BIN" ]] || fatal "PYTHON_BIN is not executable"
[[ ! -e "$OUTPUT_ROOT" ]] || fatal "test output already exists"
cd "$PROJECT_DIR"

ACTUAL_RELEASE="$("$PYTHON_BIN" -c \
  'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
[[ "$ACTUAL_RELEASE" == "$EXPECTED_RELEASE" ]] || \
  fatal "release mismatch"
grep -Fxq "$EXPECTED_RELEASE" nsanqs/RELEASE_ID.txt || \
  fatal "RELEASE_ID.txt mismatch"
INITIAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$INITIAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] || \
  fatal "reviewed source hash mismatch"

mkdir -p "$OUTPUT_ROOT" "$OUTPUT_ROOT/tmp"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TMPDIR="$OUTPUT_ROOT/tmp"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

echo "FORMAL_MULTIGPU_TEST_START release=$ACTUAL_RELEASE source=$INITIAL_SOURCE_SHA256"
srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task=8 \
  "$PYTHON_BIN" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
  -m nsanqs.train_sampler_aware \
  --smoke \
  --allow-unverified-run \
  --device cuda \
  --threads 2 \
  --lx 2 --ly 2 --n-up 2 --n-down 2 \
  --rank 2 --selected-blocks 1 --heads 2 \
  --output-dir "$OUTPUT_ROOT/cuda-formal-smoke"

FORMAL_DISTRIBUTED_RESUME_OUTPUT="$OUTPUT_ROOT/cpu-resume-smoke" \
  srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task=4 \
  "$PYTHON_BIN" -m \
  nsanqs.tools.verify_sampler_aware_formal_distributed_resume

"$PYTHON_BIN" - "$OUTPUT_ROOT" <<'PY'
import json
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
cuda = root / "cuda-formal-smoke"
history = json.loads((cuda / "history.json").read_text(encoding="utf-8"))
final = json.loads(
    (cuda / "final_fixed_target_diagnostics.json").read_text(
        encoding="utf-8"
    )
)
checkpoint = torch.load(
    cuda / "checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)
assert len(history) == 2
assert all(
    row["distributed_training"]["world_size"] == 2
    and row["distributed_training"]["model_max_abs_difference"] == 0.0
    for row in history
)
assert (
    final["distributed_evidence"]["protocol"]
    == "NSA-NQS-DISTRIBUTED-RECOVERY-v1"
)
assert len(final["acceptance"]["per_chain"]) == 4
assert (
    checkpoint["distributed_checkpoint_protocol"]
    == "NSA-NQS-DISTRIBUTED-CHECKPOINT-v1"
)
assert len(checkpoint["rank_states"]) == 2
PY

FINAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$INITIAL_SOURCE_SHA256" ]] || \
  fatal "source changed during test"
echo "FORMAL_MULTIGPU_TEST_PASS release=$ACTUAL_RELEASE source=$FINAL_SOURCE_SHA256 output=$OUTPUT_ROOT"
