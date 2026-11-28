#!/bin/bash
# Unmodified answers to the English and Polish validation requests for candidate models.
# Usage: MODELS="a b c d" sbatch --ntasks=4 screen.sbatch
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=01:15:00
#SBATCH --job-name=pllum-screen
#SBATCH --output=logs/screen-%j.log

set -euo pipefail
umask 007
module load Stages/2026 PyTorch/2.9.1
source /e/project1/e-dev-2026d09-075/fairforget/envs/lapa-py313/bin/activate
cd /e/project1/e-dev-2026d09-075/pllum-family
export BORROWING_ROOT=$PWD PYTHONPATH="$PWD/src:/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/envs/jev-deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export TYPESAFE_API_KEY=unused-on-gpu-nodes
export MODELS
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c '
models=($MODELS); m=${models[$SLURM_PROCID]}
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
python run_family.py pilot $m en && python run_family.py pilot $m pl'
