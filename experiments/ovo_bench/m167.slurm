#!/bin/bash
# ovo-167: first-option preference, 2B vs 9B, new read (qpass) vs older read (flash attention), 10 long LVBench videos.
# Submit per model: MEMC_MODEL=<model dir> OUT=results/r167/<2b|9b> [ARGS="--smoke 2"] sbatch --export=ALL -A punim0478 --qos=publicgpu
#   -p <partitions> --array=0-1 -o <log> m167.slurm   (9B: A100/H100 80 GB partitions only)
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SMT_ROOT=${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}
export PYTHONPATH=${SMT_PYTHONPATH-$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib}
cd $SMT_ROOT/experiments/ovo_bench
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
$PY m167.py --part ${SLURM_ARRAY_TASK_ID:-0} --nparts ${NPARTS:-2} --outdir $OUT $ARGS
echo "END $(date +%s)"
