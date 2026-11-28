#!/bin/bash
# Usage: SET=main sbatch guard.sbatch
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=12:00:00
#SBATCH --job-name=pllum-guard
#SBATCH --output=logs/guard-%j.log

set -euo pipefail
umask 007
module load Stages/2026 PyTorch/2.9.1
source /e/project1/e-dev-2026d09-075/fairforget/envs/lapa-py313/bin/activate
cd /e/project1/e-dev-2026d09-075/pllum-family
export BORROWING_ROOT=$PWD PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export SET
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
python score_guard.py $SET $SLURM_PROCID $SLURM_NTASKS'
