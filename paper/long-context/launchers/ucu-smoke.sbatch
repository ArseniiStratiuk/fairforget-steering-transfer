#!/bin/bash
# UCU smoke: Gemma at 32K (batch 1, chunked) and 8K (batch 2); PLLuM at 64K and 32K.
#SBATCH --partition=gpu
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=220G
#SBATCH --job-name=longctx-smoke
#SBATCH --output=logs/smoke-%j.log
source launchers/ucu-common.sh
srun --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
TASKS=("gemma 32768" "gemma 8192" "pllum 65536" "pllum 32768")
'"$PYTHON"' run_long_context.py smoke ${TASKS[$SLURM_PROCID]} || echo "TASK FAILED ${TASKS[$SLURM_PROCID]} exit $?"'
