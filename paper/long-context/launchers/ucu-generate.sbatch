#!/bin/bash
# UCU: recipient answers for every cell of one family; one request shard per GPU; resumes.
# Usage: FAMILY=gemma|pllum GRID=book|related [OFFSET=2] sbatch [--ntasks=2 --gres=gpu:2] launchers/ucu-generate.sbatch
# Four request shards in total; a 2-GPU job runs shards OFFSET and OFFSET+1.
#SBATCH --partition=gpu
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=220G
#SBATCH --job-name=longctx-generate
#SBATCH --output=logs/generate-%x-%j.log
source launchers/ucu-common.sh
export FAMILY=${FAMILY:-gemma} GRID=${GRID:-book} OFFSET=${OFFSET:-0}
srun --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
'"$PYTHON"' run_long_context.py generate $FAMILY $((OFFSET + SLURM_PROCID)) 4 $GRID || echo "TASK FAILED $FAMILY $((OFFSET + SLURM_PROCID)) exit $?"'
