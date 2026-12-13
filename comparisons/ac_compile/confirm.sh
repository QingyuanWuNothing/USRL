#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -A ecs
#SBATCH --qos=ecsgpu
#SBATCH -p swarm_h100
#SBATCH --gres=gpu:h100swarm:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --array=0-2
set -euo pipefail
cd ~/USRL
export USRL_GPU_TRAINING=1 JAX_ENABLE_COMPILATION_CACHE=false
exec tools/iridisx-usrl.sh bash -ec '
  seed=$SLURM_ARRAY_TASK_ID
  root=results/ac-compile/$SLURM_ARRAY_JOB_ID
  order=(original pi)
  if ((seed % 2)); then order=(pi original); fi
  for arm in "${order[@]}"; do
    dir="$root/$arm/$seed"
    mkdir -p "$dir"
    value=null
    if [[ $arm == pi ]]; then value=pi; fi
    /usr/bin/time -f "%e" -o "$dir/elapsed" python -m usrl.runner --method stream_ac_2026 --env JAX/CartPole-v1 --seeds "$seed" --total-steps 10000 --log-interval 1000 --checkpoint-interval 10000 --out "$dir" --set "agent.gradient_barrier=$value" --quiet
  done'
