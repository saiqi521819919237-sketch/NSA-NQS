#!/usr/bin/env bash
#SBATCH --job-name=nsanqs-ddiag-cuda
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-nsanqs-ddiag-cuda-%j.out
#SBATCH --error=slurm-nsanqs-ddiag-cuda-%j.err

set -euo pipefail

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

PROJECT_DIR="${PROJECT_DIR:?Set the isolated dev2 project directory}"
PYTHON_BIN="${PYTHON_BIN:?Set the verified nsanqs Python executable}"
EXPECTED_RELEASE="${EXPECTED_RELEASE:?Set the exact dev2 release ID}"
EXPECTED_SOURCE_SHA256="${EXPECTED_SOURCE_SHA256:?Set the exact source hash}"
OUTPUT_BASE="${OUTPUT_BASE:?Set a new user-owned test output base}"

[[ -x "$PYTHON_BIN" ]] || fatal "PYTHON_BIN is not executable"
[[ -d "$PROJECT_DIR/nsanqs" ]] || fatal "PROJECT_DIR lacks nsanqs/"
[[ "$EXPECTED_SOURCE_SHA256" =~ ^[0-9a-f]{64}$ ]] \
  || fatal "EXPECTED_SOURCE_SHA256 is malformed"

CANON_PROJECT_DIR="$("$PYTHON_BIN" -c \
  'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' \
  "$PROJECT_DIR")"
CANON_OUTPUT_BASE="$("$PYTHON_BIN" -c \
  'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' \
  "$OUTPUT_BASE")"
[[ "$CANON_PROJECT_DIR" == "$HOME"/* ]] \
  || fatal "project directory is outside the current user home"
[[ "$CANON_OUTPUT_BASE" == "$HOME"/* ]] \
  || fatal "output base is outside the current user home"

OUTPUT_ROOT="$CANON_OUTPUT_BASE/job-${SLURM_JOB_ID:?}"
[[ ! -e "$OUTPUT_ROOT" ]] || fatal "fresh output root already exists"

cd "$CANON_PROJECT_DIR"
export PYTHONPATH="$CANON_PROJECT_DIR"
export OMP_NUM_THREADS=4
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

ACTUAL_RELEASE="$("$PYTHON_BIN" -c \
  'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
[[ "$ACTUAL_RELEASE" == "$EXPECTED_RELEASE" ]] \
  || fatal "release mismatch"
ACTUAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$ACTUAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] \
  || fatal "source hash mismatch before verification"
"$PYTHON_BIN" -c \
  'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 2'

"$PYTHON_BIN" -u -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=2 \
  -m nsanqs.tools.verify_sampler_aware_distributed_diagnostics_cuda \
  --output-json "$OUTPUT_ROOT/result.json"

[[ -s "$OUTPUT_ROOT/result.json" ]] || fatal "CUDA result is missing"
"$PYTHON_BIN" -c \
  'import json,sys; value=json.load(open(sys.argv[1])); assert value["status"]=="PASS"' \
  "$OUTPUT_ROOT/result.json"

FINAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] \
  || fatal "source hash changed during verification"

printf '%s\n' \
  "DISTRIBUTED_DIAGNOSTIC_CUDA_TEST_PASS release=${ACTUAL_RELEASE} source_sha256=${FINAL_SOURCE_SHA256}" \
  | tee "$OUTPUT_ROOT/pass_marker.txt"
