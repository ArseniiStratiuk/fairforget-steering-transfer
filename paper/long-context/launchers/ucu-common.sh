# Sourced by the UCU launchers: same run as JUPITER, with UCU's copies of the Gemma root and models.
set -euo pipefail
umask 007
# Set these before sourcing: LC_ROOT (this folder), GEMMA_ROOT, PLLUM_ROOT, MODELS, PYTHON.
cd "${LC_ROOT:?set LC_ROOT}"
export GEMMA_ROOT="${GEMMA_ROOT:?set GEMMA_ROOT}" PLLUM_ROOT="${PLLUM_ROOT:?set PLLUM_ROOT}"
export CHECKPOINT_PREFIX_REMAP="/e/project1/e-dev-2026d09-075/fairforget/models=${MODELS:?set MODELS}"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PYTHON="${PYTHON:?set PYTHON}"
export BATCH_TOKEN_BUDGET=16384
# Long batch-1 generations fragment the allocator (OOM at 32K otherwise).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
