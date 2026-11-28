#!/bin/bash
# Recipient answers to the test split and Belebele; one shard per GPU.
# Usage: SET=main WORKERS=16 FIRST=0 sbatch recipient.sbatch   (runs shards FIRST..FIRST+3)
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=12:00:00
#SBATCH --job-name=pllum-recipient
#SBATCH --output=logs/recipient-%j.log

set -euo pipefail
umask 007
module load Stages/2026 PyTorch/2.9.1
source /e/project1/e-dev-2026d09-075/fairforget/envs/lapa-py313/bin/activate
cd /e/project1/e-dev-2026d09-075/pllum-family
export BORROWING_ROOT=$PWD PYTHONPATH="$PWD/src:/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/envs/jev-deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export SET WORKERS FIRST
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
python run_family.py recipient $SET $((FIRST + SLURM_PROCID)) $WORKERS || echo "TASK FAILED shard $((FIRST + SLURM_PROCID)) exit $?"'
