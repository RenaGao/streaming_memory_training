#!/bin/bash
# ovo-170 / T016 step 2: question attention per token on the full cache, Qwen3.5-2B, the 20 LVBench videos of the T009 log.
# Smoke: sbatch --array=0 ... m170.slurm with ARGS="--smoke 2 --outdir results/r170_smoke" (env ARGS, default the full run).
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r170/logs/m170_%a_%A.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Paths can be overridden for another Spartan project (2026-12-05): SMT_ROOT (repo checkout), MEMC_MODEL, SMT_PY; also pass
# SMT_PYTHONPATH (set it empty when the env has fla 0.5.2 installed: the bundled copy is identical but hides its version
# from transformers 5.5.4); also pass -A <project> -p <partitions> -o <log path> to sbatch. With nothing set, everything is as before (punim2888).
export SMT_ROOT=${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}
export MEMC_MODEL=${MEMC_MODEL:-/data/gpfs/projects/punim2888/models/Qwen3.5-2B}
export PYTHONPATH=${SMT_PYTHONPATH-$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib}   # SMT_PYTHONPATH= (empty): use the env's own fla
cd $SMT_ROOT/experiments/ovo_bench
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
mkdir -p results/r170/logs
echo "START $(date +%s)"
$PY m170.py --part $SLURM_ARRAY_TASK_ID --nparts 10 ${ARGS:-}
echo "END $(date +%s)"
