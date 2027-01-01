#!/usr/bin/env bash
# Usage: bash scripts/prepare_lvbench.sh /absolute/path/to/lvbench_videos   (files named <video id>.mp4)
set -euo pipefail
videos=${1:?folder with the LVBench videos}
[[ $videos == /* ]] || { echo "Use an absolute path"; exit 2; }
cd "$(dirname "$0")/../experiments/ovo_bench"
mkdir -p data
sed "s#__VIDEO_DIR__#${videos%/}#g" question_files/lvb_full_stream.template.jsonl > data/lvb_full_stream.jsonl
cp question_files/qsel51.json data/qsel51.json
echo "questions: $(wc -l < data/lvb_full_stream.jsonl)"
missing=$(python3 -c 'import json,os;print(len({v for v in (json.loads(l)["video"] for l in open("data/lvb_full_stream.jsonl")) if not os.path.isfile(v)}))')
echo "missing videos: $missing"
