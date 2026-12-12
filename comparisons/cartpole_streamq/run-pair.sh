#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/usrl-official.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
tar -xzf "$here/official-env.tgz" -C "$work"
export TORCH_PYTHON="$work/official-env/bin/python"
export OFFICIAL_SRC="$here/upstream"
export PAIR_OUTPUT="$here/runs"
export PYTHONPATH="$here/../.."
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_COMPILATION_CACHE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$here/../../tools/iridisx-usrl.sh" python "$here/pair.py" "$SLURM_ARRAY_TASK_ID"
