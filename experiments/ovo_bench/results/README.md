# Results

## Per-question answers

One CSV per experiment, one row per question. `correct` is the ground-truth option letter. Each method column holds the option the model chose in the
original answer order; `<method> [shift k]` is the choice when the options were shown cyclically shifted by k, mapped back to the original letter.
Accuracy of a column = share of rows where it equals `correct`.

| File | Model | Benchmark | Used for |
|---|---|---|---|
| `r150/answers_lvb.csv` | Qwen3.5-2B | LVBench, 1,549 questions | main 2B comparison, storage layout |
| `r155/answers_lvb.csv` | Qwen3.5-2B | LVBench | sum divided by age, half-life, hidden early or late store |
| `r156/answers_lvb.csv` | Qwen3.5-2B | LVBench | DeltaS, DeltaS score in the layout of First-Impression |
| `r157/answers_lvb.csv` | Qwen3.5-2B | LVBench | one ranking for all layers |
| `r158/answers_lvb.csv` | Qwen3.5-2B | LVBench | memory sizes 8,192 / 4,096 / 2,048 |
| `r153/answers_vmme.csv` | Qwen3.5-2B | Video-MME without subtitles, 2,700 questions | Full KV, First-Impression, Recent, Random |
| `r160/answers_vmme.csv` | Qwen3.5-2B | Video-MME | DeltaS |
| `r152/answers_ovo.csv`, `r154/answers_ovo.csv` | Qwen3.5-2B | OVO-Bench, backward and real-time, 1,468 questions | Full KV, First-Impression; Recent, Random |
| `r70/answers_v.csv` | Qwen3.5-9B | LVBench | storage layout (original order only) |
| `size_9b/answers_lvb.csv` | Qwen3.5-9B | LVBench, 1,533 questions | Full KV against First-Impression |

| `paper_runs/qwen9b_videomme.csv` | Qwen3.5-9B | Video-MME, 2,700 questions | all rows of the 9B comparison; DeltaS and Full KV come from separate runs |
| `paper_runs/gemma_lvbench.csv`, `gemma_videomme.csv` | Gemma 4 E4B | LVBench, Video-MME | all rows of the Gemma comparison |
| `paper_runs/qwen9b_lvbench_timing.csv` | Qwen3.5-9B | LVBench | Arrival, 1 s and 4 s windows, Running sum, Latest rescoring |
| `paper_runs/gemma_lvbench_timing.csv` | Gemma 4 E4B | LVBench | Arrival, Running sum, Latest rescoring |
| `paper_runs/qwen4b_lvbench.csv`, `qwen27b_lvbench.csv`, `qwen3vl8b_lvbench.csv` | Qwen3.5-4B, 27B, Qwen3-VL-8B | LVBench | other models |
| `paper_runs/gemma_lvbench_layout.csv` | Gemma 4 E4B | LVBench | storage layers, one ranking, sum divided by age, memory of another video |
| `paper_runs/qwen9b_lvbench_two_reads.csv`, `..._random.csv` | Qwen3.5-9B | LVBench | reading the store twice, on a First-Impression and on a Random store |
| `paper_runs/qwen2b_longvideobench.csv`, `..._budget.csv` | Qwen3.5-2B | LongVideoBench | comparison (1,337 questions); smaller memories (564 questions) |
| `paper_runs/qwen9b_screen.csv`, `..._activity_swapped.csv` | Qwen3.5-9B | 30 screen sessions | answers 60, 300, 900 and 1,800 seconds after the screen |

Most files contain a First-Impression column: the method was run again inside that job so that every difference is paired on the same GPU. These reruns
differ by up to 0.2 points. `size_9b/archive/` holds the raw records read by `an115.py`.

## Summaries

`separate_runs/summary.json` holds accuracies of the separate 9B, 2B and Gemma 4 runs on LVBench (memory sizes, reruns, only visual tokens stored) and of the reruns on
Video-MME. `orig` = original answer order, `mean4` = mean over the four cyclic orders, both in percent.
