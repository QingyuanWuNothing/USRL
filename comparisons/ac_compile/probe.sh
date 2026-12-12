#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -A ecs
#SBATCH --qos=ecsgpu
#SBATCH -p swarm_h100
#SBATCH --gres=gpu:h100swarm:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --array=0-3
set -euo pipefail
cd ~/USRL
export USRL_GPU_TRAINING=1 JAX_ENABLE_COMPILATION_CACHE=false
arms=(original pi v sarsa)
variant=${arms[$SLURM_ARRAY_TASK_ID]}
out="results/ac-compile/$SLURM_ARRAY_JOB_ID/$variant"
exec tools/iridisx-usrl.sh bash -ec '
  for r in 0 1 2; do python comparisons/ac_compile/probe.py "$1" "$2/$r" --seed "$r"; done
  python comparisons/ac_compile/probe.py "$1" "$2/profile" --trace
' bash "$variant" "$out"
