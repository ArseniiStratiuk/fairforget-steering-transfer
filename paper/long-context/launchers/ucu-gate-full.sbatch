#!/bin/bash
# UCU: Llama Guard 4 request gate, full pass after the hand-read smoke of job 1572 (gate.py).
# Drops only the 70%/30% smoke rate bars (our own sanity bars); keeps invalid-label, greedy replay and determinism checks.
# Determinism: the new smoke must equal job 1572's smoke (results/gate/smoke-1572.jsonl), and the full pass must equal the new smoke.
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
export GATE_PREVIOUS_SMOKE=results/gate/smoke-1572.jsonl
exec "$PYTHON" gate.py
