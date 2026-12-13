#!/bin/bash
# Recipient answers for every cell of one family; one request shard per GPU; resumes.
# Usage: FAMILY=gemma [GRID=related] sbatch launchers/generate.sbatch
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=12:00:00
#SBATCH --job-name=longctx-generate
#SBATCH --output=logs/generate-%x-%j.log

set -euo pipefail
umask 007
cd /e/project1/e-dev-2026d09-075/long-context
source env.sh || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export FAMILY GRID=${GRID:-book}
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
python run_long_context.py generate $FAMILY $SLURM_PROCID 4 $GRID || echo "TASK FAILED $FAMILY $SLURM_PROCID exit $?"'
