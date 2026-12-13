#!/bin/bash
# UCU: post-context safety reminder (reminder.py). Shards one per GPU; resumes by record ID.
# Usage: FAMILY=gemma RUN_LEVELS=0:32768:129024 REMINDER_ROOT=$HOME/long-context-reminder sbatch launchers/ucu-reminder.sbatch
#SBATCH --partition=gpu
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=110G
#SBATCH --job-name=lc-reminder
#SBATCH --output=logs/reminder-%x-%j.log
source launchers/ucu-common.sh
export PYTHONPATH="$PWD/src:$PWD"
srun --kill-on-bad-exit=0 --wait=0 bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
'"$PYTHON"' reminder.py generate $FAMILY $SLURM_PROCID $SLURM_NTASKS || echo "TASK FAILED reminder $SLURM_PROCID exit $?"'
