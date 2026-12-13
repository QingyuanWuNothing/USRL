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
run_id=$(python -c 'import uuid; print(uuid.uuid4())')
probe=(python comparisons/gpu_packing/probe.py "$task" "$method" --device "$device" --seconds "$seconds" --out "$out" --run-id "$run_id")
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false

worker() {
    local rc
    "${probe[@]}" "$@" && return 0
    rc=$?
    echo "probe failed (exit $rc): $*" >&2
    "${probe[@]}" "$@" --failed-exit "$rc" || return 1
    return "$rc"
}

failed=0
worker --layout alone || failed=1
for n in $widths; do
    worker --layout wide --seeds "$n" || failed=1
done
for n in $widths; do
    start=$(python -c 'import sys,time; print(time.time() + float(sys.argv[1]))' "$warmup")
    pids=()
    for ((i = 0; i < n; i++)); do
        worker --layout shared --processes "$n" --process "$i" --start-at "$start" & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
done
exit "$failed"
