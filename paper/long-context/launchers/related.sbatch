#!/bin/bash
# Related-context filler (NINJA method) with Gemma-3-12B-IT in vLLM, one worker per GPU.
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:gh200:4
#SBATCH --gpus-per-task=gh200:1
#SBATCH --time=04:00:00
#SBATCH --job-name=longctx-related
#SBATCH --output=logs/related-%j.log

umask 007
cd /e/project1/e-dev-2026d09-075/long-context
module load Stages/2026 PyTorch/2.9.1
# Engine in-process: the forked EngineCore deadlocked in torch CPU ops (job 3184012, py-spy at gpu_input_batch.py:115).
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
PY=/e/project1/e-dev-2026d09-075/fairforget/envs/baseline-vllm018-py312/bin/python
srun --gpu-bind=single:1 --kill-on-bad-exit=0 --wait=0 bash -c "
export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
PYTHONPATH='' $PY generate_related.py \$SLURM_PROCID 4 || echo TASK FAILED \$SLURM_PROCID"
