#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --qos=publicgpu
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r171/logs/%x_%A_%a.out
# ovo-171: Video-MME 9B main-table rows (Later-Use Memory first; then Later-Use, Random, Recent in one job). Script m171.py.
# ARGS with commas must go through the environment (sbatch --export splits at commas):
#   export ARGS='--part $SLURM_ARRAY_TASK_ID --nparts 16 --streams base --outdir results/r171/vmme'; sbatch --array=0-15 --export=ALL m171.slurm
# Smoke: export ARGS='--smoke 3 --streams base,Brand,Brec --outdir results/r171_smoke'; sbatch --export=ALL m171.slurm
# gpgpu098 (A100 40 GB PCIe) and gpgpu177 are excluded as in m161.slurm. The job exits with the script's code (3 = failed smoke check).
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY m171.py $ARGS"; rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
