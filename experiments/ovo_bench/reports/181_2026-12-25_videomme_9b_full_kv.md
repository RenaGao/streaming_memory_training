# ovo-181: Full KV on Qwen3.5-9B, Video-MME (reference row for ovo-171)

2026-12-24/25, Yue (with Claude). No training. How far is Later-Use Memory from keeping every KV entry?

## Setup
Qwen3.5-9B, Video-MME, all 900 videos / 2,700 questions, no subtitles, question at the video end, 4 cyclic option orders; prompt, frames and scoring as ovo-171. Every KV
entry is kept in all 8 full-attention layers, no memory limit. Script `m171.py --streams full` (md5 25ba6585, unchanged; no new code, so no new review), one GPU per video.
Jobs: smokes 37558909 (shortest video), 37558910 (longest, 59.7 min: 20 min, 55.3 GB, 439,121 entries per layer); full run by video length, fixed lists in
`results/r181/lists/`: 37562406 (under 2,200 s, any GPU), 37562407 (2,200-3,000 s) and 37562408 (3,000 s or more) on 80 GB cards; 112/112 tasks COMPLETED.
Checks: nothing evicted in any video; 112/112 first-video checks pass; no out-of-memory. Bounded rows come from ovo-171 phase B, another job: paired by question, and question
only gives the same answer on 98.1% of the questions in the two jobs. Analysis `an181.py`, output `results/r181/an181.out`.

## Main table (copied from an181.out)
| read | right (orig) | orig | mean4 | ordavg | first% | short (orig) | medium (orig) | long (orig) |
|---|---|---|---|---|---|---|---|---|
| Full KV | 2021 | 74.9 | 74.2 | 76.6 | 21.8 | 82.4 | 74.9 | 67.2 |
| Later-Use Memory | 1986 | 73.6 | 73.2 | 75.0 | 22.0 | 81.7 | 74.7 | 64.3 |
| Random | 1928 | 71.4 | 71.5 | 73.7 | 22.6 | 81.7 | 72.8 | 59.8 |
| Recent | 1754 | 65.0 | 64.9 | 67.0 | 21.6 | 81.7 | 61.4 | 51.8 |
| Question only | 1124 | 41.6 | 42.0 | 45.4 | 10.4 | 42.2 | 40.6 | 42.1 |

| difference | orig | flips + / - | mean4 | ordavg | medium (orig) | long (orig) |
|---|---|---|---|---|---|---|
| Later-Use - Full KV | -1.3 [-2.3, -0.3] | 71 / 106 | -1.0 [-1.5, -0.4] | -1.6 [-2.5, -0.7] | -0.2 [-2.0, +1.6] | -2.9 [-5.2, -0.6] |
| Random - Full KV | -3.4 [-4.6, -2.3] | 70 / 163 | -2.7 [-3.4, -2.0] | -2.8 [-3.9, -1.8] | -2.1 [-4.0, -0.2] | -7.4 [-10.1, -4.8] |
| Recent - Full KV | -9.9 [-11.5, -8.3] | 91 / 358 | -9.3 [-10.5, -8.0] | -9.6 [-11.2, -8.0] | -13.4 [-16.4, -10.4] | -15.4 [-18.8, -12.1] |

orig = original option order (main score); mean4 = mean over the 4 orders; ordavg = option scores averaged over the orders before the argmax (analysis only). 95% CI:
video-level bootstrap, 10,000 draws; flips in the original order. Hand count from the per-question files: Full KV 2,021 of 2,700 right.

Share of the gap from Recent to Full KV that is closed (original order): Later-Use Memory 87% (long videos 81%), Random 65% (long 52%).

## Verdict
Reference row for the main table. Later-Use Memory is 1.3 points below Full KV ([-2.3, -0.3]), level on medium videos and 2.9 points below on long ones ([-5.2, -0.6]), with 8,192
entries per layer against up to 439,121. On 9B, unlike 2B (ovo-153), the full cache is the best read: Later-Use Memory comes close to it and does not beat it.

## Against the DeltaS paper
Our Full KV (74.9) agrees with the paper's (74.5) for the same model and benchmark, so the evaluation itself is close. The gap in the Random rows (ours 71.4, paper 63.1) then
comes mainly from how Random is built: the paper drops whole chunks, ours keeps random tokens per layer and KV head. Recent still differs by 3.2 points (65.0 / 61.8).

## Limits
Full KV and the bounded rows come from different jobs (noise about 0.3 points in ovo-171). One benchmark; LVBench Full KV on 9B is in ovo-03 (59.6% on 1,533 questions).
