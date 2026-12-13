#!/bin/bash
# Smoke test: full window and 32K for both families, one task per GPU.
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=01:30:00
#SBATCH --job-name=longctx-smoke
#SBATCH --output=logs/smoke-%j.log

set -euo pipefail
umask 007
cd /e/project1/e-dev-2026d09-075/long-context
source env.sh || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
TASKS=("gemma 129024" "gemma 32768" "pllum 129024" "pllum 32768")
python run_long_context.py smoke ${TASKS[$SLURM_PROCID]} || echo "TASK FAILED ${TASKS[$SLURM_PROCID]} exit $?"'
