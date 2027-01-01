# First-Impression Memory

**Seconds to Judge, an Hour to Remember: First-Impression Memory for Streaming Video Models**

<p align="center"><a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#demo"><img src="docs/assets/buttons/btn_demo.png" height="36" alt="Demo"></a> <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#method"><img src="docs/assets/buttons/btn_method.png" height="36" alt="Method"></a> <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#results"><img src="docs/assets/buttons/btn_results.png" height="36" alt="Results"></a> <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#explore"><img src="docs/assets/buttons/btn_explore.png" height="36" alt="Explore"></a> <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#memory"><img src="docs/assets/buttons/btn_memory.png" height="36" alt="Memory size"></a> <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#start"><img src="docs/assets/buttons/btn_start.png" height="36" alt="Get started"></a></p>

<p align="center">
  <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#demo">
    <img src="docs/assets/first_impression_demo.gif" width="720" alt="A 64-minute video streams past three memories of the same size; at the end each is asked the kids' hair colour">
  </a>
  <br>
  <sub>One LVBench video (63.8 min), Qwen3.5-2B, three memories with the same budget. Asked at the end what colour the two kids' hair is
  (shown at 01:12), First-Impression Memory answers Green (correct); Random and Keep newest answer Black.
  The <a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html">project page</a> has the interactive version of every section below.</sub>
</p>

A pretrained video-language model watches a long video once, in order, and must answer questions that arrive only afterwards.
Its key/value (KV) cache has a fixed budget, so most visual tokens must be discarded before any question is known.
**First-Impression Memory** judges each token in the few seconds after it arrives, freezes that score, and keeps the highest-scoring tokens.

<details open>
<summary><b>Method</b> — judge each token by the attention it receives just after it arrives</summary>

<br>

The video is processed in one-second chunks. While a visual KV entry $j$ sits in the protected recent window, every new chunk $k$
attends to it with the model's ordinary attention weights $A_{q\to j}$. First-Impression Memory adds these weights up:

$$
u_j \;=\; \sum_{k\,:\,j \in \mathcal{W}_k} \;\sum_{q \in \mathcal{Q}_k} A_{q\to j}
$$

where $\mathcal{Q}_k$ are the queries of chunk $k$ and $\mathcal{W}_k$ is the recent window chunk $k$ sees. When the entry
leaves the window its score is frozen, and each storing layer and KV head keeps its top-$C$ entries by $u_j$. Nothing is trained, and
the kept entries are read by plain attention. Random and Recent change only the score: a uniform random number, or the token
position (keeps the newest entries). The selection rule is `stream100` in `experiments/ovo_bench/m100lib.py`.

<a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#method">Animated version →</a>
</details>

<details open>
<summary><b>Results</b> — same memory budget, different rule for what to keep</summary>

<br>

Accuracy in %. All bounded methods average 8,192 entries per cache-owning layer.

| Model | Method | LVBench | Video-MME all | long | medium | short |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | Full KV (unbounded, reference) | 59.6 | 74.9 | 67.2 | 74.9 | 82.4 |
| | Recent | 38.2 | 65.0 | 51.8 | 61.4 | 81.7 |
| | Random | 48.7 | 71.4 | 59.8 | 72.8 | 81.7 |
| | DeltaS (our implementation) | 47.6 | 71.1 | 61.3 | 70.3 | 81.8 |
| | **First-Impression Memory** | **56.6** | **73.6** | **64.3** | **74.7** | 81.7 |
| Gemma 4 E4B | Full KV (unbounded, reference) | 40.4 | 55.7 | 47.0 | 53.6 | 66.7 |
| | Recent | 28.7 | 50.6 | 39.9 | 45.6 | 66.2 |
| | Random | 34.3 | 54.1 | 44.2 | 51.6 | 66.4 |
| | **First-Impression Memory** | **42.5** | **56.6** | **48.8** | **54.3** | **66.6** |

On LVBench with Qwen3.5-9B, First-Impression Memory is ahead of Random by 7.8 points (95% CI 5.8 to 9.9), of DeltaS by 8.9 (6.5 to 11.3) and
of Recent by 18.4 (15.4 to 21.4). Full KV on Qwen3.5-9B covers 1,533 of the 1,549 LVBench questions.

<a href="https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#results">Interactive charts, six models and scoring schedules →</a>
</details>

<details open>
<summary><b>Explore</b> and <b>Memory size</b> — on the project page</summary>

<br>

- [Explore](https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#explore): drag through the hour and see which of the 84 patches of 01:12 each memory still holds.
- [Memory size](https://anonymous.4open.science/w/streaming_memory_training-ACL-2027/index.html#memory): KV cache against video length on Qwen3.5-9B. First-Impression Memory stays at 268 MB; Full KV reaches 15.4 GB
  on the 63.8-min demo video.
</details>

## Code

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

## Citation

```bibtex
@misc{firstimpression2027,
  title  = {Seconds to Judge, an Hour to Remember: First-Impression Memory for Streaming Video Models},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```

## Demo

The demo shows one LVBench video (YouTube id `28CIeC8cZks`) with the actual scores and retention decisions of the three
same-budget rules (Keep newest = Recent in the table). Frames are shown for research illustration.
The project page is [`docs/index.html`](docs/index.html); the demo alone is [`docs/demo/index.html`](docs/demo/index.html).
Both run offline.

## License

Code: [MIT](LICENSE). Models and datasets: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
