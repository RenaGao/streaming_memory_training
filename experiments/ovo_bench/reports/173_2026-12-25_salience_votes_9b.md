# ovo-173: do salience-weighted votes make a better later-use score? Qwen3.5-9B, LVBench full set

2026-12-14/25, Bryan (with Claude). No training. Rules: tasks/T018_salience_votes_9b_accuracy.md §0 (written before the run).

## Setup
Qwen3.5-9B, LVBench 103 videos / 1,549 q, M = 8,192, store layers 3/7/11/15 at 2x, frozen later-use score, top-k per (layer, KV head).
Five streams per video in one job (m173.py, md5 5a12a60e, sequential mode; review reviews/173_review.md), differing only in how the
tokens of a new 1-s chunk vote when they score the recent window: base (today: every token votes 1); sal (visual voters weighted by the
attention they receive from the rest of their own second, capped at 5, mean 1); shuf (the sal weights shuffled within the chunk: content
control); top (top 25% visual voters by salience vote 4, others 0); rand25 (a random 25% vote 4: control for top). Plus question only (Q).
Jobs: Spartan smokes 36922907 / 37006237 (passed), full runs 36922908 (deeplearn, parts 0-31 used; 32-39 cancelled 2026-12-25, covered
below) and 37006238 (public queue, parts 0-1); GPU handoff cluster parts 19-39 (59 videos, issue 20; fork CaC033 branch
handoff-results-2026-12-23 @ 6df2ce6), of which the 20 videos Spartan had not run are used. Kept: 83 videos from Spartan, 20 from the
handoff cluster (results/r173/lvb; handoff copy unchanged in results/r173_handoff/). GPU-h: 25.6 Spartan (kept videos) + 27.0 handoff
cluster (all 59) = 52.6 spent; 35.3 for the 103 kept videos.
Analysis an173.py (md5 4c3fc66e), output results/r173/an173.out. Video-level bootstrap, 2,000 draws, seed 173.

## Checks (copied from an173.out)
1,549 q / 103 videos; mode seq on all; per video |weight mean - 1| <= 2.4e-07, entries over base 0; every video: same number of
stored entries per layer in all 5 streams. GPUs: H100 PCIe 73, A100-SXM4 15, A100 PCIe 6, H100 HBM3 4, L20 3, A800 2 videos.
39 videos ran on both clusters: same answer in 94.2-95.8% of reads per stream (Q 97.1%); paired differences on their 600 q agree in sign
(e.g. top - base -2.17 Spartan vs -1.83 handoff; sal - base -1.50 vs -1.00).

## Main table (copied from an173.out)
| stream | correct (orig.) | orig. % | mean of 4 orders % |
|---|---|---|---|
| base | 873 | 56.36 | 56.92 |
| sal | 851 | 54.94 | 56.05 |
| shuf | 876 | 56.55 | 57.33 |
| top | 842 | 54.36 | 55.13 |
| rand25 | 880 | 56.81 | 56.78 |
| Q | 427 | 27.57 | 29.10 |

| comparison | orig. order [95% CI] | flips + / - (orig.) | mean of 4 orders [95% CI] |
|---|---|---|---|
| sal - base | -1.42 [-3.03, +0.20] | +50 / -72 | -0.87 [-1.85, +0.11] |
| sal - shuf | -1.61 [-3.26, +0.07] | +55 / -80 | -1.28 [-2.21, -0.30] |
| shuf - base | +0.19 [-0.91, +1.34] | +39 / -36 | +0.40 [-0.22, +0.97] |
| top - base | -2.00 [-3.57, -0.33] | +56 / -87 | -1.79 [-2.82, -0.74] |
| top - rand25 | -2.45 [-4.14, -0.78] | +58 / -96 | -1.65 [-2.66, -0.61] |
| rand25 - base | +0.45 [-0.77, +1.67] | +54 / -47 | -0.15 [-0.87, +0.62] |
| base - Q | +28.79 [+25.61, +32.07] | +558 / -112 | +27.82 [+25.39, +30.28] |

Longer half (> 61.1 min, 777 q), orig. order: sal - base -1.67 [-4.20, +1.05], top - base -2.32 [-4.68, +0.23]; shorter half (772 q):
sal - base -1.17 [-3.08, +0.83], top - base -1.68 [-3.88, +0.45]. Per question type (orig., stream - base): key information retrieval
(196 q) sal -4.59 [-9.01, -0.53], top -4.08, shuf -2.04, rand25 -4.08; other types all CIs include 0 except shuf +1.96 [+0.17, +3.78] on
entity recognition. Full tables in an173.out.

## Rules (written before the run) and verdict
sal: point estimate below today, CI includes 0 (orig. -1.42 [-3.03, +0.20]): **not measurable; no gain**; and below its shuffled control
in the 4-order mean (-1.28 [-2.21, -0.30]). top: CI below 0 against today (-2.00 [-3.57, -0.33]) and against rand25 (-2.45 [-4.14, -0.78]):
by T018 §0 **killed** (evidence-second coverage does not pay; close the vote-weighting line). Shuffled weights and random voters tie with
today. No method change: today's equal votes stay.

## Limits
One benchmark, one model. Videos come from two clusters and several GPU types; every comparison is within one job per video, and the 39
videos run twice agree in sign. The longer-half and per-type splits are secondary and not corrected for multiple comparisons.
