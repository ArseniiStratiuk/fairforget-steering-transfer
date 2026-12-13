# Environment for the long-context run (source it on JUPITER). The paths are specific to our project; edit them.
module load Stages/2026 PyTorch/2.9.1
source /e/project1/e-dev-2026d09-075/fairforget/envs/lapa-py313/bin/activate
cd /e/project1/e-dev-2026d09-075/long-context
export PYTHONPATH="$PWD/src:$PWD/pydeps:/e/project1/e-dev-2026d09-075/fairforget-steering-transfer/envs/jev-deps:${PYTHONPATH:-}"
