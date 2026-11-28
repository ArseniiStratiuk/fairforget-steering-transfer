#!/bin/bash
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:gh200:4
#SBATCH --time=05:00:00
#SBATCH --job-name=lapa-system-prompt-experiments
#SBATCH --output=logs/lapa-system-prompt-experiments-%j.log
# Safety system prompt with each frozen borrowed addition (system_prompt_borrowed: the prompt
# alone and with the four borrowed directions), then the prompt in the other language
# (system_prompt_crossed). Both sets run in this job, one test and Belebele shard per GPU,
# so the crossed and matched prompt answers share machine and batch size. Batch 32 matches
# the frozen_addition shards that give the borrowed-alone answers.
set -euo pipefail
umask 007
module load Stages/2026 GCCcore/14.3.0 PyTorch/2.9.1
cd "${BORROWING_ROOT:?set BORROWING_ROOT to the run root}"
F=results/final/sibling-refusal-borrowing-v1
export PYTHONPATH="$PWD/$F/full-runtime-src:$PWD/$F:${PYTHONPATH:-}"
export GENERATION_BATCH=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
PY=python
nvidia-smi --query-gpu=index,name,memory.used --format=csv
pids=()
for gpu in 0 1 2 3; do
  (CUDA_VISIBLE_DEVICES=$gpu $PY $F/run_lapa_main.py system_prompt_borrowed $gpu 4 > logs/system_prompt_borrowed-w$gpu-$SLURM_JOB_ID.log 2>&1 \
    && CUDA_VISIBLE_DEVICES=$gpu $PY $F/run_lapa_main.py system_prompt_crossed $gpu 4 > logs/system_prompt_crossed-w$gpu-$SLURM_JOB_ID.log 2>&1) &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait $pid || status=1; done
exit $status
