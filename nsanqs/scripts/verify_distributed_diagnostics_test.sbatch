#!/usr/bin/env bash
#SBATCH --job-name=nsanqs-ddiag-v2
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-nsanqs-ddiag-v2-%j.out
#SBATCH --error=slurm-nsanqs-ddiag-v2-%j.err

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
if [[ -e "$OUTPUT_ROOT" ]]; then
  fatal "fresh output root already exists: $OUTPUT_ROOT"
fi
mkdir -p "$OUTPUT_ROOT"

cd "$CANON_PROJECT_DIR"
export PYTHONPATH="$CANON_PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

ACTUAL_RELEASE="$("$PYTHON_BIN" -c \
  'from nsanqs.release import RELEASE_ID; print(RELEASE_ID)')"
[[ "$ACTUAL_RELEASE" == "$EXPECTED_RELEASE" ]] \
  || fatal "release mismatch"
ACTUAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$ACTUAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] \
  || fatal "source hash mismatch before verification"

"$PYTHON_BIN" -u -m nsanqs.tools.verify_sampler_aware_distributed_diagnostics \
  | tee "$OUTPUT_ROOT/verification_stdout.txt"

FINAL_SOURCE_SHA256="$("$PYTHON_BIN" -c \
  'from nsanqs.source_hash import source_tree_hash; print(source_tree_hash())')"
[[ "$FINAL_SOURCE_SHA256" == "$EXPECTED_SOURCE_SHA256" ]] \
  || fatal "source hash changed during verification"

printf '%s\n' \
  "DISTRIBUTED_DIAGNOSTIC_TEST_PASS release=${ACTUAL_RELEASE} source_sha256=${FINAL_SOURCE_SHA256}" \
  | tee "$OUTPUT_ROOT/pass_marker.txt"
