#!/bin/bash
#SBATCH --job-name=nsanqs-dist-stage-control
#SBATCH --partition=test
# Set your own allocation with sbatch --account if required.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=slurm-nsanqs-dist-stage-control-%j.out
#SBATCH --error=slurm-nsanqs-dist-stage-control-%j.err

set -euo pipefail

: "${PROJECT_DIR:?PROJECT_DIR must name the isolated development tree}"
: "${PYTHON_BIN:?PYTHON_BIN must name the verified Python interpreter}"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""

"$PYTHON_BIN" \
  -m nsanqs.tools.verify_sampler_aware_distributed_stage_control
