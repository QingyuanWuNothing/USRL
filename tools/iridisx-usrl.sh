#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/usrl.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
if [[ ${USRL_GPU_TRAINING:-0} == 1 || ${1:-} == usrl-run || ( ${2:-} == -m && ${3:-} == usrl.runner ) ]]; then
    tar -xzf "$root/usrl-gpu-training-0.7.2.tar.gz" -C "$work"
    tar -xzf "$root/usrl-gpu-atari-1.2.9.tar.gz" -C "$work"
    if [[ -f "$root/usrl-extra-suites.tar.gz" ]]; then
        mkdir "$work/extra-suites"
        tar -xzf "$root/usrl-extra-suites.tar.gz" -C "$work/extra-suites"
        export PYTHONPATH="$work/extra-suites${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export XDG_DATA_HOME="$work/env/share"
    export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$root/.jax-cache}"
else
    tar -xzf "$root/iridisx-env.tar.gz" -C "$work"
fi
export PATH="$work/env/bin:$PATH"
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$root"
if [[ ${1:-} == usrl-run ]]; then
    shift
    set -- python -m usrl.runner "$@"
fi
python -c 'import jax; d, = jax.devices(); print(d.device_kind, flush=True); assert d.platform == "gpu" and d.device_kind == "NVIDIA H100 80GB HBM3"'
"$@"
