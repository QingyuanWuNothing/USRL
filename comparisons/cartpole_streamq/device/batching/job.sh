#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
export PYTHONPATH="$here:$here/..:$root"
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_COMPILATION_CACHE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$root/tools/iridisx-usrl.sh" python "$here/run.py"
