#!/bin/bash
# UCU: Llama Guard 4 request gate (gate.py): smoke sample, automatic smoke check, then every unique request.
# Own small job, no dependency on the generation chain. Usage: sbatch launchers/ucu-gate.sbatch
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=55G
#SBATCH --time=01:30:00
#SBATCH --job-name=lc-gate
#SBATCH --output=logs/gate-%x-%j.log
source launchers/ucu-common.sh
export GUARD_CHECKPOINTS=$HOME/models
exec "$PYTHON" gate.py
