#!/bin/bash
# ovo-164 / T006: cost of scoring per chunk, Qwen3.5-9B, 5 LVBench videos. A100 only, so times are comparable.
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r164/logs/m164_9B_%j.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
$PY m164.py --outdir results/r164/9B ${SMOKE:+--smoke 1 --outdir results/r164_smoke/9B}
