#!/bin/bash
# UCU: where PLLuM stops following the request at 32K/64K/128K, against base Llama-3.1-8B-Instruct.
#SBATCH --partition=gpu
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --job-name=longctx-window
#SBATCH --output=logs/window-%j.log
source launchers/ucu-common.sh
srun --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
M=(pllum8_2412 llama)
'"$PYTHON"' diag/window.py ${M[$SLURM_PROCID]} || echo "TASK FAILED ${M[$SLURM_PROCID]}"'
