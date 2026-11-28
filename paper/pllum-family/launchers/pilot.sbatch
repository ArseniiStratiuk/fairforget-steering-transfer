#!/bin/bash
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=02:30:00
#SBATCH --job-name=pllum-pilot
#SBATCH --output=logs/pilot-%j.log

set -euo pipefail
umask 007
module load Stages/2026 PyTorch/2.9.1
source /e/project1/e-dev-2026d09-075/fairforget/envs/lapa-py313/bin/activate
cd /e/project1/e-dev-2026d09-075/pllum-family
export BORROWING_ROOT=$PWD PYTHONPATH="$PWD/src:/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/envs/jev-deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export TYPESAFE_API_KEY=unused-on-gpu-nodes
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c '
models=(llama pllum_chat pllum); m=${models[$SLURM_PROCID]}
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
python check_port.py $m && python run_family.py pilot $m en && python run_family.py pilot $m pl'
