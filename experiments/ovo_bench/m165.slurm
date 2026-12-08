#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r165/logs/%x_%j.out
# ovo-165: LongVideoBench validation main-table rows (full KV, Later-Use Memory, Random, Recent, DeltaS, question only), Qwen3.5-2B.
# Submit: sbatch --array=0-47 --export=ALL,SCRIPT=m165.py,ARGS="--part \$SLURM_ARRAY_TASK_ID --nparts 48" m165.slurm
# Smoke:  sbatch --export=ALL,SCRIPT=m165.py,ARGS="--smoke 3 --outdir results/r165_smoke" m165.slurm
# ARGS with commas (e.g. --streams full,base,Brand,Brec,DSorig or --videos a,b): sbatch --export splits at commas, so pass them through
# the environment instead:  export SCRIPT=m165.py ARGS='--part $SLURM_ARRAY_TASK_ID --nparts 36 --outdir results/r165/lvbv'; sbatch --array=0-35 --export=ALL m165.slurm
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-2B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY $SCRIPT $ARGS"
echo "END $(date +%s)"
