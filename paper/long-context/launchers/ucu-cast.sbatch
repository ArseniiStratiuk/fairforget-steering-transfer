#!/bin/bash
# UCU: CAST pilot on Gemma (cast.py): condition vector, condition-point grid search, smoke checks, similarity sweep.
# Resumable; touch results/gemma/cast/STOP to end it cleanly.
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=11:30:00
#SBATCH --job-name=lc-cast
#SBATCH --output=logs/cast-%x-%j.log
source launchers/ucu-common.sh
export CAST_WORKER=${CAST_WORKER:-0}
exec "$PYTHON" cast.py
