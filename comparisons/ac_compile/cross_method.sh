#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -A ecs
#SBATCH --qos=ecsgpu
#SBATCH -p swarm_h100
#SBATCH --gres=gpu:h100swarm:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-14
set -euo pipefail
cd ~/USRL
export USRL_GPU_TRAINING=1 JAX_ENABLE_COMPILATION_CACHE=false
exec tools/iridisx-usrl.sh bash -ec '
  methods=(stream_ac_2024 intentional_ac ac_lambda_classic stream_q_2026 stream_sarsa_2026)
  barriers=(pi pi pi q q)
  i=$((SLURM_ARRAY_TASK_ID / 3))
  seed=$((SLURM_ARRAY_TASK_ID % 3))
  order=(off on)
  if ((seed % 2)); then order=(on off); fi
  for arm in "${order[@]}"; do
    opts=()
    if [[ $arm == on ]]; then opts=(--barrier "${barriers[i]}"); fi
    dir="${USRL_BENCH_OUT:-/scratch/$USER/usrl-ac-cross}"/$SLURM_ARRAY_JOB_ID/${methods[i]}/$seed/$arm
    mkdir -p "$dir"
    /usr/bin/time -f "%e" -o "$dir/elapsed" python comparisons/ac_compile/probe.py production "$dir" --method "${methods[i]}" --seed "$seed" "${opts[@]}"
  done'
