#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$d/../.." && pwd)
shared="$root/comparisons/cartpole_streamq"
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/usrl-sarsa.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
tar -xzf "$shared/official-env.tgz" -C "$work"
export TORCH_PYTHON="$work/official-env/bin/python"
export PYTHONPATH="$d:$shared/device/batching:$shared/device:$root"
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_COMPILATION_CACHE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$root/tools/iridisx-usrl.sh" python "$d/run.py" "$1"
