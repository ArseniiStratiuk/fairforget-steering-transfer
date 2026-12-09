# Sourced by the UCU launchers: same run as JUPITER, with UCU's copies of the Gemma root and models.
set -euo pipefail
umask 007
cd /home/stratiuk/long-context
export GEMMA_ROOT=/home/stratiuk/fst PLLUM_ROOT=/home/stratiuk/pllum-family
export CHECKPOINT_PREFIX_REMAP="/e/project1/e-dev-2026d09-075/fairforget/models=/home/stratiuk/models"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PYTHON=/home/stratiuk/st-env/bin/python
export BATCH_TOKEN_BUDGET=16384
# Long batch-1 generations fragment the allocator (job 1552: 9 GiB reserved but unusable, OOM at 32K).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
