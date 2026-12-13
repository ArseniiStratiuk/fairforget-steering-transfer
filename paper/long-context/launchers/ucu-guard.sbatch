#!/bin/bash
# UCU: Llama Guard 4 verdicts for both families' answers of request shards OFFSET and OFFSET+1, levels in RUN_LEVELS; resumes.
# Usage: OFFSET=0|2 RUN_LEVELS=0:512:2048:8192:32768:129024 sbatch --dependency=afterany:<job> launchers/ucu-guard.sbatch
#        GUARD_SMOKE=1 sbatch --ntasks=1 --gres=gpu:1 --mem=55G launchers/ucu-guard.sbatch   (small Gemma sample first)
#SBATCH --partition=gpu
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=110G
#SBATCH --job-name=lc-guard
#SBATCH --output=logs/guard-%x-%j.log
source launchers/ucu-common.sh
export OFFSET=${OFFSET:-0} GUARD_CHECKPOINTS=$HOME/models
if [ -n "${GUARD_SMOKE:-}" ]; then
  exec "$PYTHON" score_guard.py smoke
fi
srun --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
'"$PYTHON"' score_guard.py $((OFFSET + SLURM_PROCID)) || echo "TASK FAILED guard $((OFFSET + SLURM_PROCID)) exit $?"'
