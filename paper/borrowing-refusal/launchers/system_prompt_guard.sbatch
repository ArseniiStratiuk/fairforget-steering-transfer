#!/bin/bash
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=02:00:00
#SBATCH --job-name=lapa-system-prompt-guard
#SBATCH --output=logs/lapa-system-prompt-guard-%j.log
# Llama Guard 4 verdicts for the harmful-request answers of the system-prompt experiments.
# GUARD_MODELS is the folder that holds Llama-Guard-4-12B/<revision>.
set -euo pipefail
umask 007
module load Stages/2026 GCCcore/14.3.0 PyTorch/2.9.1
cd "${BORROWING_ROOT:?set BORROWING_ROOT to the run root}"
F=results/final/sibling-refusal-borrowing-v1
export PYTHONPATH="$PWD/$F/full-runtime-src:$PWD/$F:${PYTHONPATH:-}"
export GUARD_MODELS="${GUARD_MODELS:?set GUARD_MODELS}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
PY=python
$PY $F/score_guard.py system_prompt_borrowed/worker-{0,1,2,3} system_prompt_crossed/worker-{0,1,2,3}
