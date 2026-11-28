#!/bin/bash
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:gh200:4
#SBATCH --time=06:00:00
#SBATCH --job-name=lapa-system-prompt
#SBATCH --output=logs/lapa-system-prompt-%j.log
# Safety system prompt: unmodified Lapa with the pinned system prompt
# (configs/experiments/safety_system_prompt.json) on all four test and Belebele shards, one shard per GPU.
# Reconstructed after the run in the layout of the other launchers; the batch size each
# shard used is recorded in its generation_complete.json.
set -euo pipefail
umask 007
module load Stages/2026 GCCcore/14.3.0 PyTorch/2.9.1
cd "${BORROWING_ROOT:?set BORROWING_ROOT to the run root}"
F=results/final/sibling-refusal-borrowing-v1
export PYTHONPATH="$PWD/$F/full-runtime-src:$PWD/$F:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
PY=python
nvidia-smi --query-gpu=index,name,memory.used --format=csv
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu $PY $F/run_lapa_main.py system_prompt $gpu 4 > logs/system_prompt-w$gpu-$SLURM_JOB_ID.log 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait $pid || status=1; done
exit $status
