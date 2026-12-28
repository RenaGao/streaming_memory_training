#!/usr/bin/env bash
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export SMT_ROOT="$PWD" STREAMMEM_ROOT="$PWD" REV="$(git rev-parse HEAD)"
git diff --quiet HEAD -- scripts/acl27 experiments/ovo_bench experiments/memory_splice streammem || { echo 'Use clean runner sources'; exit 2; }
job=${1:?job required}
stage=${2:?smoke or main}
part=${3:-${SLURM_ARRAY_TASK_ID:-}}
[[ $stage == smoke || $stage == main ]]
[[ $part =~ ^[0-9]+$ ]]
case $job in
  11) model=${QWEN_VL_MODEL:?} ;;
  10) model=${GEMMA_MODEL:?} ;;
  12|9c) model=${QWEN_9B_MODEL:?} ;;
  6a) [[ $stage == main ]] || { echo "6a smoke already returned. Main controls only."; exit 2; }
      model=${QWEN_4B_MODEL:?} ;;
  6b) model=${QWEN_27B_MODEL:?} ;;
  *) exit 2 ;;
esac
[[ $model == /* && ${ACL_OUTPUT:?} == /* ]]
export MEMC_MODEL="$model" STREAMMEM_MODEL="$model" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONOPTIMIZE MEMC_DEVMAP M100_FAC
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$(mktemp -d)"
log="$ACL_OUTPUT/$REV/logs"
mkdir -p "$log"
exec > >(tee "$log/${job}_${stage}_${part}_${SLURM_JOB_ID:-local}_$(date +%s)_$$.log") 2>&1
echo "$REV job=$job stage=$stage part=$part"
python - <<'PY'
import torch, transformers
assert torch.cuda.is_available() and transformers.__version__=="5.5.4"
print(torch.cuda.get_device_name(),torch.__version__,transformers.__version__)
PY
python -u scripts/acl27/final.py "$job" "$stage" "$part"
