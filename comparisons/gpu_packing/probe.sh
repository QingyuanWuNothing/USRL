#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
tasks=(JAX/CartPole-v1 MinAtar/Breakout-v1 Brax/hopper JAXtari/pong EnvPool/Pong-v5)
methods=(stream_q_2026 stream_q_2026 stream_ac_2026 stream_q_2026 stream_q_2026)
i=$SLURM_ARRAY_TASK_ID
out="results/gpu-packing/$SLURM_ARRAY_JOB_ID/$i.csv"
exec bash comparisons/gpu_packing/layouts.sh "${tasks[$i]}" "${methods[$i]}" "$out"
