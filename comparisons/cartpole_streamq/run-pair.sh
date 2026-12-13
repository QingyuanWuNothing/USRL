#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export TORCH_PYTHON="${TORCH_PYTHON:-python}"
export OFFICIAL_SRC="$here/upstream"
export PAIR_OUTPUT="$here/runs"
export PYTHONPATH="$here/../.."
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_COMPILATION_CACHE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$here/pair.py" "${SLURM_ARRAY_TASK_ID:-${1:-0}}"
