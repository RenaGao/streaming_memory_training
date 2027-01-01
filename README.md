# First-Impression Memory for Streaming Video Models

Code and results for the submission *Seconds to Judge, an Hour to Remember: First-Impression Memory for Streaming Video Models*.

<p align="center">
  <img src="docs/assets/first_impression_demo.gif" width="720" alt="A 64-minute video streams past three memories of the same size; at the end each is asked the hair colour of two kids">
  <br>
  <sub>One LVBench video (63.8 min), Qwen3.5-2B, three memories of the same size. Asked at the end about a detail shown at 01:12, First-Impression Memory
  answers correctly; Random and Keep newest do not. <a href="docs/index.html">docs/index.html</a> is the interactive project page: open it in a browser.</sub>
</p>

A pretrained vision-language model watches a video once, in order, and answers questions that arrive only afterwards. Its key-value (KV) cache has a
fixed budget, so most visual tokens must be discarded before any question is known. First-Impression Memory protects each token for a short window
after it arrives, adds up the attention it receives from the chunks that follow, and freezes that score when the window closes. Each storing layer and
KV head then keeps its highest-scoring tokens. Nothing is trained.

The selection rule is `stream100` in `experiments/ovo_bench/m100lib.py`.

## Layout

| Path | Contents |
|---|---|
| `experiments/ovo_bench/m*lib.py`, `experiments/memory_splice/` | shared code: model loading, video input, streaming loop, question pass |
| `experiments/ovo_bench/m*.py`, `gemma*.py`, `ovo_stream*.py` | evaluation scripts (GPU) |
| `experiments/ovo_bench/an*.py` | analysis scripts that print the tables (CPU) |
| `scripts/acl27/` | scoring schedules, screen recall, video generation, and the 4B / 27B / Gemma / Qwen3-VL runs |
| `experiments/ovo_bench/question_files/` | LVBench questions in the streaming format, with a placeholder for the video folder |
| `experiments/ovo_bench/results/` | per-question answers and summaries; see its [README](experiments/ovo_bench/results/README.md) |
| `docs/` | project page with the demo (`index.html`, no server needed) |

Names used in the scripts: `base` (also `ours`, `b1`, `r0`) = First-Impression Memory, `Brand` / `rand` = Random, `Brec` / `recent` = Recent,
`DSorig` / `DS` = DeltaS (our implementation), `full` = Full KV, `Q` = question only, `other` = another video's memory. `@o0` to `@o3` are the four
cyclic answer orders, `@o0` being the original one.

## Which script produces which result

Scripts are in `experiments/ovo_bench/` unless a path is given.

| Paper item | Evaluation | Analysis |
|---|---|---|
| **Main comparison** | | |
| Qwen3.5-9B, LVBench: Recent, Random, DeltaS, ours, another video's memory, question only | `m161.py` | |
| Qwen3.5-9B, LVBench: Full KV (1,533 questions) | `ovo_stream6.py --cond full` | `an115.py` |
| Qwen3.5-9B, Video-MME: Recent, Random, ours | `m171.py` | `an_main_rows.py 171` |
| Qwen3.5-9B, Video-MME: Full KV | `m171.py --streams full` | `an181.py` |
| Qwen3.5-9B, Video-MME: DeltaS | `scripts/acl27/run_final.sh 12` | |
| Gemma 4 E4B, LVBench and Video-MME | `gemma1.py` | `an_main_rows.py 179`, `180` |
| **Other models, LVBench** | | |
| Qwen3.5-2B: Recent, Random, ours | `m150.py` | `an150.py` |
| Qwen3.5-2B: DeltaS | `m156.py` | `an156.py` |
| Qwen3.5-2B and 4B: Full KV; 4B: ours | `m115a.py` | `an115.py` |
| Qwen3.5-4B: Random, Arrival | `scripts/acl27/run_final.sh 6a` | |
| Qwen3.5-27B | `scripts/acl27/run_final.sh 6b` | |
| Qwen3-VL-8B | `scripts/acl27/run_final.sh 11` | |
| **Assessment timing** | | |
| Qwen3.5-2B: Arrival, Running sum, Latest rescoring, fixed and adaptive windows | `m162.py` | `an162.py` |
| Qwen3.5-9B: same schedules, 1 s and 4 s windows, retention by age, attention fade | `scripts/acl27/run.sh 4` | `scripts/acl27/team.py ... job4` |
| Gemma 4 E4B: Arrival, Running sum, Latest rescoring | `scripts/acl27/run_final.sh 10` | |
| Salience weighting, shuffled weights, salient and random quarter | `m173.py` | `an173.py` |
| Sum divided by age, sum with half-life | 2B `m155.py`; 9B `ovo_stream9.py`; Gemma `gemma2b.py` | `an155.py`, `analyze_unfreeze.py`, `an_gemma2.py` |
| **Storage layout and controls** | | |
| 2B: all layers, late half, score also biases reading | `m150.py` | `an150.py` |
| 2B: early or late store hidden from the question | `m155.py` | `an155.py` |
| 2B: one ranking for all layers | `m157.py` | `an157.py` |
| 9B: early or late store hidden | `m67.py` | `an67.py` |
| 9B: all layers, single share in the early half | `m70.py` | `an70.py` |
| Gemma: first two layers, middle two layers, one ranking, another video's memory | `gemma2b.py` | `an_gemma2.py` |
| Only visual tokens stored | Qwen `m157ck.py --kv-algo visual_shared --kv-no-shared-all`; Gemma `gemma_rc.py` (`rc_nonvis0`) | `an157ck.py` |
| Same storage layers for all rules, 9B | `ovo_stream6.py` | |
| Same storage layers for DeltaS and ours, 2B | `m156.py` | `an156.py` |
| Reading the store twice | 9B `m175.py`, `m177.py`; Gemma `gemma3r.py` | `an174.py`, `an177.py`, `an_gemma3r.py`, `an190.py` |
| **Memory size and cost** | | |
| 9B at 8,192 / 4,096 / 2,048, and the separate reruns on LVBench | `m157ck.py --mbud` | `an157ck.py` |
| Separate reruns on Video-MME | `run_vmme_suite.py` | |
| 2B at three sizes | `m158.py` | `an158.py` |
| LongVideoBench at three sizes | `m165.py` | `an_main_rows.py 165b` |
| Time and GPU memory | `m164.py` | `an164.py` |
| **Other benchmarks, Qwen3.5-2B** | | |
| Video-MME | `m153.py`; DeltaS `m160.py` | `an153.py`, `an160.py` |
| LongVideoBench | `m165.py` (question file: `m165q.py`) | `an_main_rows.py 165` |
| OVO-Bench | `m152.py`; Recent and Random `m154g.py` (question file: `prep_ovo.py`) | `an154g.py` |
| **Applications** | | |
| Screen recall | `scripts/acl27/run.sh 9`; activity swapped `scripts/acl27/run_final.sh 9c` | `scripts/acl27/team.py ... job9` |
| Screen sessions | `scripts/acl27/stimuli.py`, rendered in `scripts/acl27/screens.zip` | |
| Video generation | `scripts/acl27/h3.py` (`scripts/acl27/run.sh 8`) | `scripts/acl27/audit_job8.py` |

## Setup

Python 3.10 and one CUDA GPU per process. Peak memory for bounded runs is about 21 GB on Qwen3.5-9B; Full KV needs up to 80 GB. Videos are decoded into
host memory, so allow about 120 GB of RAM for the longest ones.

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Models: `Qwen/Qwen3.5-2B`, `-4B`, `-9B`, `-27B`, `google/gemma-4-E4B-it`, `Qwen/Qwen3-VL-8B-Instruct`. The video-generation study also needs
MiniMax-H3 and a streaming-cache package for it (`h3_stream_kv`), which is not included here.

Videos are not included. For LVBench, put the files `<video id>.mp4` in one folder and run

```bash
bash scripts/prepare_lvbench.sh /path/to/lvbench_videos
```

Video-MME, LongVideoBench and OVO-Bench use one JSON row per question in `experiments/ovo_bench/data/` (`videomme/vmme_stream.jsonl`,
`longvideobench/lvb_stream.jsonl`, `ovo_mcq_rtbt.jsonl`) with the fields of the LVBench file.

## Running

```bash
export SMT_ROOT=$PWD MEMC_MODEL=/path/to/Qwen3.5-9B GEMMA_MODEL=/path/to/gemma-4-E4B-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd experiments/ovo_bench
python m161.py --smoke 3 --outdir results/r161_smoke/lvb   # one short video, with built-in equality checks
python m161.py --part 0 --nparts 32                        # one of 32 parts
```

Every script writes one file per video and skips finished videos, so a run can be split over GPUs and resumed. Set `MEMC_MODEL` to the checkpoint of the
size in the table above. The scripts in `scripts/acl27/` run from the repository root; `run_final.sh` takes its checkpoint from `QWEN_VL_MODEL`,
`GEMMA_MODEL`, `QWEN_4B_MODEL`, `QWEN_9B_MODEL` or `QWEN_27B_MODEL` (absolute paths), and both write to `ACL_OUTPUT`. Run the `smoke` stage before `main`:

```bash
export ACL_OUTPUT=/path/to/output QWEN_VL_MODEL=/path/to/Qwen3-VL-8B-Instruct
bash scripts/acl27/run_final.sh 11 smoke 0
bash scripts/acl27/run_final.sh 11 main 0      # parts 0-31
bash scripts/acl27/run.sh 4 smoke 0            # needs MEMC_MODEL
bash scripts/acl27/run.sh 4 main 0             # parts 0-31
```

Checks that need no GPU or checkpoint:

```bash
(cd experiments/ovo_bench && python kv_algo.py && python gemma_rc.py --unit-test)
PYTHONPATH=$PWD STREAMMEM_ROOT=$PWD python scripts/acl27/test_final.py
```

## License

Code: [MIT](LICENSE). Models and datasets: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
