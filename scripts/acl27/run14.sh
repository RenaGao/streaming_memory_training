#!/usr/bin/env bash
# One visible GPU per process. Run from the pinned repository root.
set -euo pipefail
cd "${SMT_ROOT:-$(git rev-parse --show-toplevel)}"
export SMT_ROOT="$PWD" STREAMMEM_ROOT="$PWD" REV="$(git rev-parse HEAD)"
stage=${1:?smoke or main}
part=${2:-${SLURM_ARRAY_TASK_ID:-0}}
case "$stage/$part" in
    smoke/0|main/[0-9]|main/[12][0-9]|main/3[01]) ;;
    *) echo 'Use smoke 0 or main 0..31'; exit 2 ;;
esac
git diff --quiet HEAD -- scripts/acl27 experiments/ovo_bench experiments/memory_splice streammem || { echo 'Use unmodified checkout'; exit 2; }
export STREAMMEM_MODEL="${MEMC_MODEL:?absolute local Qwen3.5-9B checkpoint}"
out="${ACL_OUTPUT:?shared output directory}/$REV"
[[ "$MEMC_MODEL" == /* && "$out" == /* ]]
mkdir -p "$out/logs"
stamp="${SLURM_JOB_ID:-local}_$(date +%s)_$$"
exec > >(tee "$out/logs/14_${stage}_${part}_$stamp.log") 2>&1
echo "REV=$REV job=14 stage=$stage part=$part out=$out"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONOPTIMIZE M100_FAC MEMC_DEVMAP
export TRITON_CACHE_DIR="$(mktemp -d)"
test -s "$MEMC_MODEL/config.json"
test -s experiments/ovo_bench/data/lvb_full_stream.jsonl
test -s experiments/ovo_bench/r47_seed_index.json
python -c 'import torch,transformers; assert torch.cuda.device_count()==1 and transformers.__version__=="5.5.4"; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())'
python -u scripts/acl27/job14.py "$stage" "$part" --out "$out"
echo "GPU_DONE 14 $stage $part $REV"
