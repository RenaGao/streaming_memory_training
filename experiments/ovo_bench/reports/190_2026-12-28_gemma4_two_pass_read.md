# ovo-190: the two-pass read of PR 14 on Gemma 4 E4B, LVBench full set, two independent runs

2026-12-28, Yue (with Claude). No training. GPU handoff Job 3 (internal name gemma-3), run outside Spartan by CaC033 (author of PR 14) and by cklxx;
checks, scoring and records on our side. Same question as ovo-175/177 (Qwen3.5-9B): does the read help, and more on our store than on a Random store?

## Setup
Gemma 4 E4B, LVBench 103 videos / 1,549 q, stores and plain read of ovo-176/179. gemma3r.py (md5 5049e5a3; review: reviews/gemma3r_review.md) keeps the
Later-Use and the Random store in the same job. Reads: plain; raw (second read biased by the question's own attention at layers 17 / 23);
raw_nogate (raw without the KL gate); sub (template part projected out); sub_ts (sub + timestamp rule = PR 14 as shipped); other (another question's bias, control).
Data: branch handoff-results-2026-12-23 of each runner's fork, commits f857cff4 (CaC033) and c4bbdf6e (cklxx), copied to results/rg3_handoff/<runner>.
Checks: 103 videos / 1,549 q in both; answers and videos match our question file; every recorded first-video check passes (58 and 26); peak 23.0 GB.
Our an_gemma3r.py gives the same tables as the runners posted. GPUs: A100 / A800 / H20 / L20 (CaC033), H20 (cklxx); 18.11 + 18.42 GPU-h as reported by them.
The two runs give the same answer on 86.8% (ours) and 87.6% (Random) of the questions with the plain read.

## Main table (mean of the two runs, copied from an190.out)
| read | ours, original | ours, mean of 4 orders | random, original | random, mean of 4 orders |
|---|---|---|---|---|
| plain | 43.1 | 44.2 | 34.3 | 35.0 |
| raw | 43.5 | 44.6 | 34.5 | 35.6 |
| raw_nogate | 43.3 | 43.8 | 37.3 | 38.4 |
| sub | 44.1 | 45.3 | 35.1 | 35.8 |
| sub_ts | 44.5 | 45.6 | 35.2 | 36.3 |
| other | 41.3 | 42.1 | 34.1 | 35.0 |

| read - plain, mean of 4 | ours, CaC033 | ours, cklxx | ours, both | random, both | gain(ours) - gain(random) |
|---|---|---|---|---|---|
| raw | +0.5 [-0.4, +1.5] | +0.2 [-0.8, +1.2] | +0.4 [-0.5, +1.2] | +0.6 [+0.2, +1.0] | -0.2 [-1.1, +0.7] |
| raw_nogate | -0.4 [-1.7, +0.8] | -0.4 [-1.6, +0.7] | -0.4 [-1.5, +0.6] | +3.4 [+2.5, +4.3] | -3.9 [-5.3, -2.4] |
| sub | +1.3 [+0.3, +2.2] | +0.8 [-0.2, +1.8] | +1.0 [+0.2, +1.8] | +0.9 [+0.4, +1.3] | +0.2 [-0.8, +1.1] |
| sub_ts | +1.8 [+0.9, +2.7] | +1.0 [-0.0, +1.9] | +1.4 [+0.6, +2.2] | +1.3 [+0.7, +1.9] | +0.1 [-0.9, +1.1] |
| other | -2.2 [-3.1, -1.3] | -2.1 [-3.0, -1.2] | -2.2 [-3.0, -1.4] | -0.0 [-0.3, +0.3] | -2.1 [-2.9, -1.4] |

Flips + / - on ours, original order: raw 83 / 78 and 91 / 81; sub_ts 98 / 78 and 97 / 73 (CaC033, cklxx).
Lead of our store with the plain read: +8.7 [+6.3, +11.2] original, +9.2 [+7.4, +11.2] mean of 4 orders (ovo-179: +8.2 original).
95% CI: video-level bootstrap, 10,000 draws.

## Rules (written before the runs; raw - plain, mean of 4 orders) and verdict
Both runs agree: raw helps our store **False**; raw helps the Random store **True**; larger gain on our store **False**.
Verdict: **a generic read, as on Qwen3.5-9B; not a contribution of Later-Use Memory**. PR 14 as shipped (sub_ts) adds +1.4 on our store and
+1.3 on Random, so any store gets it; it was not the read the rule was set on.

## Limits
One benchmark. "Mean of the two runs" averages two runs of the same questions, so its CI covers videos, not GPU types. Order-averaged
scores are for analysis, not for the main table.
