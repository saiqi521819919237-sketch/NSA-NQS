#!/bin/bash

set -euo pipefail
umask 077

EXPECTED_RELEASE="NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev5"
EXPECTED_SOURCE_SHA256="1c0d156c3049db3072e633f1aa08bd2fd2675bbcbc7df29a379388b175c3a5b8"
PROJECT_DIR="${PROJECT_DIR:?PROJECT_DIR is required}"
PYTHON_BIN="${PYTHON_BIN:?PYTHON_BIN is required}"
PROFILE="${NSANQS_PROFILE:?NSANQS_PROFILE is required}"
GPUS="${NSANQS_GPUS:?NSANQS_GPUS is required}"
RUN_ID="${NSANQS_RUN_ID:?NSANQS_RUN_ID is required}"
JOB_TOKEN="${SLURM_JOB_ID:-manual}"
PARTITION="${SLURM_JOB_PARTITION:-unknown}"
RUN_ROOT="$PROJECT_DIR/results_107/$RUN_ID"
TRAINING_DIR="$RUN_ROOT/training"
PREFLIGHT_REPORT="$RUN_ROOT/preflight-${JOB_TOKEN}.json"
BENCHMARK_LOG="$RUN_ROOT/benchmark_2x2-${JOB_TOKEN}.log"
REPORT_DIR="$RUN_ROOT/report"
TMP_ROOT="$RUN_ROOT/tmp/$JOB_TOKEN"

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

[[ -d "$PROJECT_DIR" ]] || fatal "project directory is missing"
[[ -x "$PYTHON_BIN" ]] || fatal "Python is not executable"
[[ "$PARTITION" == P107-A100 || "$PARTITION" == P107-RTX5090 ]] || \
  fatal "job must run in P107-A100 or P107-RTX5090, got $PARTITION"
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || fatal "invalid run id"

if [[ -e "$RUN_ROOT" && "$PROFILE" != evidence ]]; then
  fatal "output collision: $RUN_ROOT"
fi
if [[ "$PROFILE" == evidence && -e "$RUN_ROOT" && ! -f "$TRAINING_DIR/checkpoint.pt" ]]; then
  fatal "evidence output exists without a resumable checkpoint: $RUN_ROOT"
fi

mkdir -p "$RUN_ROOT" "$REPORT_DIR" "$TMP_ROOT"
cd "$PROJECT_DIR"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export TMPDIR="$TMP_ROOT"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE
unset GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_RUN_ID

ACTUAL_RELEASE="$($PYTHON_BIN -c 'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
ACTUAL_SOURCE_SHA256="$($PYTHON_BIN -c 'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$ACTUAL_RELEASE" == "$EXPECTED_RELEASE" ]] || fatal "release mismatch"
[[ "$ACTUAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] || fatal "source hash mismatch"

echo "NSANQS_107_START job=$JOB_TOKEN profile=$PROFILE partition=$PARTITION gpus=$GPUS"
echo "release=$ACTUAL_RELEASE source=$ACTUAL_SOURCE_SHA256 host=$(hostname)"
nvidia-smi
"$PYTHON_BIN" - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA is unavailable inside the GPU job"
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("visible_gpus", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print("gpu", index, torch.cuda.get_device_name(index))
PY

"$PYTHON_BIN" -u -m nsanqs.preflight_sampler_aware \
  --device cuda \
  --output "$PREFLIGHT_REPORT"

"$PYTHON_BIN" - "$PREFLIGHT_REPORT" "$EXPECTED_RELEASE" "$EXPECTED_SOURCE_SHA256" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["status"] == "PASS", report
assert report["release_id"] == sys.argv[2], report
assert report["code_sha256"] == sys.argv[3], report
print("107_PREFLIGHT_PASS")
PY

"$PYTHON_BIN" -u -m nsanqs.benchmark_sampler_aware_2x2 --U 4.0 \
  2>&1 | tee "$BENCHMARK_LOG"

TRAIN_ARGS=(
  --preflight-report "$PREFLIGHT_REPORT"
  --device cuda
  --threads "${SLURM_CPUS_PER_TASK:-4}"
  --output-dir "$TRAINING_DIR"
)

case "$PROFILE" in
  smoke)
    TRAIN_ARGS+=(
      --smoke
      --lx 2 --ly 2 --n-up 2 --n-down 2 --U 4.0
      --seed 107 --reference-seed 107
      --checkpoint-every 1 --log-every 1
    )
    ;;
  quick)
    TRAIN_ARGS+=(
      --lx 4 --ly 4 --n-up 8 --n-down 8 --U 4.0
      --seed 107 --reference-seed 107
      --steps 48 --max-steps 48 --stage3-min-steps 12
      --stage1-fraction 0.25
      --stage-gate-window 6 --min-stage-gate-audits 2
      --allow-ungated-stage2 --allow-ungated-stage3
      --chains 32 --batch-size 32 --warmup 4
      --sweeps-between 1 --max-sweeps-between 8
      --mcmc-diagnostic-sweeps 2
      --mcmc-diagnostic-every 6
      --mcmc-diagnostic-min-draws 16
      --max-mcmc-diagnostic-age-steps 6
      --gradient-audit-interval-steps 6
      --gradient-audit-max-age-steps 6
      --gradient-audit-replicas 4
      --gradient-audit-batch-size 8
      --physical-variance-audit-every 6
      --physical-variance-max-age-steps 6
      --stage2-exact-steps 2
      --exact-local-energy
      --residual-samples 16
      --embed-dim 64 --heads 4 --nsa-layers 2
      --rank 8 --selected-blocks 2
      --checkpoint-every 8 --log-every 1
    )
    ;;
  distributed)
    TRAIN_ARGS+=(
      --lx 6 --ly 6 --n-up 18 --n-down 18 --U 4.0
      --seed 107 --reference-seed 107
      --steps 20 --max-steps 20 --stage3-min-steps 1
      --stage1-fraction 0.10
      --stage-gate-window 4 --min-stage-gate-audits 2
      --allow-ungated-stage2 --allow-ungated-stage3
      --chains 64 --batch-size 64 --warmup 4
      --sweeps-between 1 --max-sweeps-between 8
      --mcmc-diagnostic-sweeps 2
      --mcmc-diagnostic-every 4
      --mcmc-diagnostic-min-draws 16
      --max-mcmc-diagnostic-age-steps 4
      --gradient-audit-interval-steps 4
      --gradient-audit-max-age-steps 4
      --gradient-audit-replicas 4
      --gradient-audit-batch-size 8
      --physical-variance-audit-every 4
      --physical-variance-max-age-steps 4
      --stage2-exact-steps 1
      --residual-samples 32
      --residual-samples-min 32 --residual-samples-max 128
      --embed-dim 64 --heads 4 --nsa-layers 2
      --rank 8 --selected-blocks 2
      --checkpoint-every 4 --log-every 1
    )
    ;;
  evidence)
    TRAIN_ARGS+=(
      --steps 1200 --max-steps 1400 --stage3-min-steps 200
      --checkpoint-every 25 --log-every 10
    )
    if [[ -f "$TRAINING_DIR/checkpoint.pt" ]]; then
      CHECKPOINT_SHA256="$(sha256sum "$TRAINING_DIR/checkpoint.pt" | awk '{print $1}')"
      TRAIN_ARGS+=(
        --resume "$TRAINING_DIR/checkpoint.pt"
        --resume-sha256 "$CHECKPOINT_SHA256"
      )
      echo "resuming evidence checkpoint sha256=$CHECKPOINT_SHA256"
    else
      TRAIN_ARGS+=(
        --lx 4 --ly 4 --n-up 8 --n-down 8 --U 4.0
        --seed 42 --reference-seed 42
        --chains 64 --batch-size 64 --warmup 10
        --exact-local-energy --residual-samples 32
      )
    fi
    ;;
  *)
    fatal "unknown profile: $PROFILE"
    ;;
esac

set +e
if [[ "$PROFILE" == distributed ]]; then
  srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
    "$PYTHON_BIN" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node="$GPUS" --max-restarts=0 \
    -m nsanqs.train_sampler_aware "${TRAIN_ARGS[@]}"
  TRAIN_STATUS=$?
else
  srun --kill-on-bad-exit=1 --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
    "$PYTHON_BIN" -u -m nsanqs.train_sampler_aware "${TRAIN_ARGS[@]}"
  TRAIN_STATUS=$?
fi
set -e

if [[ "$TRAIN_STATUS" -eq 99 ]]; then
  echo "SAFE_CHECKPOINT_WRITTEN resubmit with NSANQS_RUN_ID=$RUN_ID"
  exit 99
fi
[[ "$TRAIN_STATUS" -eq 0 ]] || fatal "training exited status=$TRAIN_STATUS"

FINAL_SOURCE_SHA256="$($PYTHON_BIN -c 'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$ACTUAL_SOURCE_SHA256" ]] || fatal "source changed during run"

"$PYTHON_BIN" competition_107/build_107_report.py \
  --project-dir "$PROJECT_DIR" \
  --run-dir "$TRAINING_DIR" \
  --preflight-report "$PREFLIGHT_REPORT" \
  --benchmark-log "$BENCHMARK_LOG" \
  --output-dir "$REPORT_DIR" \
  --profile "$PROFILE" \
  --partition "$PARTITION" \
  --job-id "$JOB_TOKEN"

echo "NSANQS_107_PASS profile=$PROFILE output=$RUN_ROOT"
