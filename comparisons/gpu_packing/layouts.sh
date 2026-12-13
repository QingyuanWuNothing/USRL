#!/bin/bash
# layouts.sh TASK METHOD OUT.csv [DEVICE] : measure the three ways of putting N seeds on one device.
#   alone   1 process, 1 seed
#   wide    1 process, N seeds batched in one program           (changes the batch shape)
#   shared  N processes, 1 seed each, timed over the same window (keeps each run's program)
set -euo pipefail
task=$1 method=$2 out=$3 device=${4:-gpu}
widths=${WIDTHS:-"4 16 64"}
seconds=${SECONDS_PER_WINDOW:-30}
warmup=${COMPILE_ALLOWANCE:-240}     # seconds allowed for all processes of a shared group to compile
probe="python comparisons/gpu_packing/probe.py $task $method --device $device --seconds $seconds --out $out"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false

$probe --layout alone
for n in $widths; do
    $probe --layout wide --seeds "$n"
done
for n in $widths; do
    start=$(python -c "import time; print(time.time() + $warmup)")
    pids=()
    for ((i = 0; i < n; i++)); do
        $probe --layout shared --processes "$n" --process "$i" --start-at "$start" & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
