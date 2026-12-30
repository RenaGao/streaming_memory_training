#!/usr/bin/env bash
# One GPU per invocation. Start from the repository root, including under srun.
set -euo pipefail
cd "${SMT_ROOT:-$(git rev-parse --show-toplevel)}"
export SMT_ROOT="$PWD" STREAMMEM_ROOT="$PWD"
export REV="$(git rev-parse HEAD)"
git diff --quiet HEAD -- scripts/acl27 experiments/ovo_bench experiments/memory_splice streammem || { echo "Use unmodified checkout"; exit 2; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONOPTIMIZE M100_FAC MEMC_DEVMAP
job=${1:?job 4, 8, 9 or 13}
stage=${2:?stage}
part=${3:-${SLURM_ARRAY_TASK_ID:-0}}
[[ "$part" =~ ^[0-9]+$ ]]
case "$job/$stage" in
    13/smoke|4/smoke|9/smoke|9/read|9/pilot|8/smoke) [[ $part == 0 ]] ;;
    13/main|4/main|9/main|8/main|8/pilot|8/reference) ;;
    *) echo "Invalid job or stage"; exit 2 ;;
esac
out="${ACL_OUTPUT:-$PWD/results/acl27}/$REV"
mkdir -p "$out/logs"
export TRITON_CACHE_DIR="$(mktemp -d)"
stamp="${SLURM_JOB_ID:-local}_$(date +%s)_$$"
exec > >(tee "$out/logs/${job}_${stage}_${part}_$stamp.log") 2>&1
echo "REV=$REV job=$job stage=$stage part=$part out=$out"
python - <<'PY'
import torch,importlib.metadata as md
assert torch.cuda.is_available()
for k in ['torch','transformers','flash-attn','fla-core','diffusers','accelerate','decord']:
    try: print(k,md.version(k))
    except md.PackageNotFoundError: pass
print(torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory)
PY
if [[ "$job" == 8 ]]; then
    export PYTHONPATH="${H3_CODE:?absolute pinned checkout}:$PYTHONPATH"
    test -f "${H3_MODEL:?absolute local checkpoint}/modular_model_index.json"
    python scripts/acl27/h3.py "$stage" "$part" --chunks "${H3_CHUNKS:-0}" --out "$out"
else
    export STREAMMEM_MODEL="${MEMC_MODEL:?absolute local Qwen3.5-9B checkpoint}"
    test -f "$MEMC_MODEL/config.json"
    test -s experiments/ovo_bench/data/lvb_full_stream.jsonl
    if [[ "$job" == 4 || "$job" == 13 ]]; then test -s experiments/ovo_bench/r47_seed_index.json; fi
    python -c 'import transformers; assert transformers.__version__=="5.5.4"'
    if [[ "$stage" == read ]]; then
        python scripts/acl27/qwen.py 9 read 0 --blank --out "$out"
    fi
    python scripts/acl27/qwen.py "$job" "$stage" "$part" --out "$out"
fi
echo "GPU_DONE $job $stage $part $REV"
