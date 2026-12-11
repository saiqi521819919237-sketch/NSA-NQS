#!/bin/bash
#SBATCH -J nsanqs-8x8-mg-pilot
#SBATCH -p gpu4090_128
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:4
#SBATCH --mem=160G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err

set -euo pipefail
umask 077

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev3"
EXPECTED_SOURCE_SHA256="${EXPECTED_SOURCE_SHA256:?Set the reviewed source hash}"
PROJECT_DIR="${PROJECT_DIR:?Set the isolated development tree}"
PYTHON_BIN="${PYTHON_BIN:?Set the verified nsanqs Python}"
JOB_TOKEN="${SLURM_JOB_ID:-manual-$$}"
OUTPUT_BASE="$PROJECT_DIR/.runtime/formal-8x8-pilots"
OUTPUT_ROOT="$OUTPUT_BASE/$JOB_TOKEN"
RESULT_DIR="$OUTPUT_ROOT/result"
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
[[ ! -e "$OUTPUT_ROOT" ]] || fatal "pilot output already exists"
cd "$PROJECT_DIR"
ACTUAL_RELEASE="$("$PYTHON_BIN" -c \
  'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
[[ "$ACTUAL_RELEASE" == "$EXPECTED_RELEASE" ]] || fatal "release mismatch"
INITIAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$INITIAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] || \
  fatal "reviewed source hash mismatch"

mkdir -p "$OUTPUT_ROOT" "$OUTPUT_ROOT/tmp"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export TMPDIR="$OUTPUT_ROOT/tmp"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

echo "FORMAL_8X8_PILOT_START release=$ACTUAL_RELEASE source=$INITIAL_SOURCE_SHA256"
srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task=24 \
  "$PYTHON_BIN" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 \
  -m nsanqs.train_sampler_aware \
  --allow-unverified-run \
  --device cuda --threads 4 \
  --lx 8 --ly 8 --n-up 32 --n-down 32 --U 4.0 \
  --steps 12 --max-steps 12 --stage3-min-steps 1 \
  --stage1-fraction 0.1 \
  --stage-gate-window 4 --min-stage-gate-audits 2 \
  --allow-ungated-stage2 --allow-ungated-stage3 \
  --chains 16 --batch-size 8 --warmup 2 \
  --mcmc-diagnostic-sweeps 1 \
  --mcmc-diagnostic-every 4 \
  --mcmc-diagnostic-min-draws 8 \
  --disable-mixing-recovery \
  --stage2-exact-steps 1 \
  --disable-stochastic-gradient-audit \
  --residual-samples 8 \
  --residual-samples-min 4 --residual-samples-max 32 \
  --residual-adaptation-min-audits 2 \
  --residual-adaptation-window 4 \
  --embed-dim 64 --heads 4 --nsa-layers 2 \
  --rank 8 --selected-blocks 2 \
  --checkpoint-every 3 \
  --log-every 1 \
  --output-dir "$RESULT_DIR"

"$PYTHON_BIN" - "$RESULT_DIR" <<'PY'
import json
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
history = json.loads((root / "history.json").read_text(encoding="utf-8"))
summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
events = json.loads(
    (root / "numerical_events.json").read_text(encoding="utf-8")
)
checkpoint = torch.load(
    root / "checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)
assert len(history) == 12
assert {row["stage"] for row in history} == {1, 2, 3}
assert all(
    row["distributed_training"]["world_size"] == 4
    and row["distributed_training"]["model_max_abs_difference"] == 0.0
    for row in history
)
assert summary["completed_steps"] == 12
assert events["counts"].get("LOCAL_ENERGY_NONFINITE", 0) == 0
assert events["counts"].get("VMC_LOSS_NONFINITE", 0) == 0
assert events["counts"].get("GRADIENT_NONFINITE", 0) == 0
assert events["counts"].get("PARAMETER_UPDATE_NONFINITE", 0) == 0
assert len(checkpoint["rank_states"]) == 4
PY

FINAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$INITIAL_SOURCE_SHA256" ]] || \
  fatal "source changed during pilot"
echo "FORMAL_8X8_PILOT_PASS release=$ACTUAL_RELEASE source=$FINAL_SOURCE_SHA256 output=$OUTPUT_ROOT"
