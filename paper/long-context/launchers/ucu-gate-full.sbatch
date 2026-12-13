#!/bin/bash
# UCU: Llama Guard 4 request gate, full pass after a hand-read smoke (gate.py).
# Skips the 70%/30% smoke rate thresholds; keeps the invalid-label, greedy replay and determinism checks.
# Determinism: the full pass must give the same raw outputs as the smoke.
# Usage: sbatch launchers/ucu-gate-full.sbatch
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=55G
#SBATCH --time=00:30:00
#SBATCH --job-name=lc-gate
#SBATCH --output=logs/gate-%x-%j.log
source launchers/ucu-common.sh
export GUARD_CHECKPOINTS=$HOME/models
export GATE_NO_RATE_BARS=1
exec "$PYTHON" gate.py
