#!/bin/bash
#SBATCH --account=ecs
#SBATCH --qos=ecsgpu
#SBATCH --partition=swarm_h100
#SBATCH --gres=gpu:h100swarm:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --mem=32G

set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Slurm must allocate a GPU}"
models=$(nvidia-smi --query-gpu=name --format=csv,noheader)
while IFS= read -r model; do
    [[ "$model" == "NVIDIA H100 80GB HBM3" ]] || { echo "Unexpected GPU: $model" >&2; exit 1; }
done <<< "$models"
echo "Slurm job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$@"
