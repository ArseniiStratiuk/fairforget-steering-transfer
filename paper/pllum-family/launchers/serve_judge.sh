#!/bin/bash
# Login node: answer queued Jev requests from GPU jobs (GPU nodes have no network).
module load Stages/2026 PyTorch/2.9.1
source /e/project1/e-dev-2026d09-075/fairforget/envs/lapa-py313/bin/activate
cd /e/project1/e-dev-2026d09-075/pllum-family
export BORROWING_ROOT=$PWD PYTHONPATH="$PWD/src:/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/envs/jev-deps:${PYTHONPATH:-}"
export TYPESAFE_API_KEY=$(cat ~/.config/steering-transfer/jev-key)
exec python run_family.py serve-judge
