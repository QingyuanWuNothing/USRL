#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --array=0-3
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export JAX_ENABLE_COMPILATION_CACHE=false
arms=(original pi v sarsa)
variant=${arms[$SLURM_ARRAY_TASK_ID]}
out="results/ac-compile/$SLURM_ARRAY_JOB_ID/$variant"
exec bash -ec '
  for r in 0 1 2; do python comparisons/ac_compile/probe.py "$1" "$2/$r" --seed "$r"; done
  python comparisons/ac_compile/probe.py "$1" "$2/profile" --trace
' bash "$variant" "$out"
