#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -A ecs
#SBATCH --qos=ecsgpu
#SBATCH -p swarm_h100
#SBATCH --gres=gpu:h100swarm:1
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
set -euo pipefail
cd ~/USRL
export USRL_GPU_TRAINING=1
tasks=(JAX/CartPole-v1 MinAtar/Breakout-v1 Brax/hopper JAXtari/pong EnvPool/Pong-v5)
methods=(stream_q_2026 stream_q_2026 stream_ac_2026 stream_q_2026 stream_q_2026)
i=$SLURM_ARRAY_TASK_ID
out="results/gpu-packing/$SLURM_ARRAY_JOB_ID/$i.csv"
exec tools/iridisx-usrl.sh bash comparisons/gpu_packing/layouts.sh "${tasks[$i]}" "${methods[$i]}" "$out"
