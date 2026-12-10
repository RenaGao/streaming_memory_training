# ovo-170 What does each question read, per token, and how much of it does each memory keep? (T016 step 2, 2026-12-11)

## Setup
- Ticket T016 (#18), section 4b (rules written 2026-12-10 before the run); Bryan 2026-12-10: "please proceed". Offline diagnostic
  (uses LVBench evidence annotations). Qwen3.5-2B, the 20 LVBench videos of the T009 log (ovo-166), all 277 questions.
- GPU part (`m170.py`, `m170.slurm`): full KV cache (no memory limit, built with m90lib.full_encode), reads at the 4 cyclic option
  orders; at the original order a read-only hook records, per store layer (3/7/11) and KV head, the question's attention on every
  token (`results/r170/<video>.qatt.npz`). Smoke 36601008 (all checks passed: cache length, token chunks equal the T009 log, read with
  hook = without, captured weights x values = attention output); full 36601078 (array 0-9, all COMPLETED). Review: `reviews/170_review.md`.
- CPU part (`an170.py`, job 36674041, output `results/r170/question_reads.json`): image tokens only. Attention kept = share of the
  question's attention on image tokens that falls on tokens a memory keeps; read tokens = top 1% of image tokens by that attention.
  Memories replayed as in ovo-169 (same size per unit). Per video = mean over units and questions; mean over videos; 95% CI by
  video-level bootstrap. Replay check: min 0.99997, pass.

## Results (an170.py, printed table)
Target check: evidence enrichment of the question attention (layer 3, head 0; 224 questions with a span <= 120 s): median 1.20,
share > 1: 0.603.

| memory | attention kept | read tokens kept | attention kept, right / wrong |
|---|---|---|---|
| current score | 0.170 | 0.217 | 0.169 / 0.172 |
| random keep | 0.036 | 0.035 | 0.036 / 0.036 |
| even spread, random inside | 0.036 | 0.036 | 0.035 / 0.036 |
| even spread, by score inside | 0.102 | 0.130 | 0.102 / 0.102 |
| rank settles | 0.162 | 0.202 | 0.163 / 0.162 |
| half-life | 0.165 | 0.210 | 0.164 / 0.167 |
| per head | 0.164 | 0.207 | 0.164 / 0.165 |
| fixed 1 s | 0.152 | 0.188 | 0.154 / 0.152 |
| fixed 2 s | 0.159 | 0.198 | 0.160 / 0.159 |
| fixed 4 s | 0.163 | 0.205 | 0.163 / 0.165 |

Differences in attention kept: current - even spread (random inside) +0.134 [+0.114, +0.158]; current - random +0.134 [+0.114, +0.158];
spread by score - spread random +0.066 [+0.053, +0.080]; spread by score - current -0.068 [-0.079, -0.058]; vs current: rank settles
-0.008 [-0.011, -0.005], half-life -0.005 [-0.006, -0.004], per head -0.006 [-0.007, -0.004], fixed 1 s -0.018 [-0.023, -0.013],
2 s -0.011 [-0.015, -0.007], 4 s -0.007 [-0.009, -0.004].

Full-cache accuracy (counted by the lead from the per-question files; not printed by an170): 100/277 at the original order,
157/277 order-averaged.

| Rule (written before) | Decision |
|---|---|
| per-token target meaningful (median evidence enrichment >= 2) | False (1.20): numbers are descriptive only |
| current score vs even spread on attention kept | score keeps more (CI above 0) |
| room for a better score (current attention kept <= 0.50) | True (0.170): CPU-only scoring ticket T017 |

## Verdict
Diagnostic. With about 3.6% of image tokens, the current score keeps 17% of the question's attention, 4.7 times random keep and
even spread; every window rule keeps slightly less (0.5-1.8 points). Attention kept is the same for questions the full cache answers
right and wrong. The full-cache 2B question looks at its evidence seconds only 1.2 times more than chance, so this target is weak.

## Limits
- The target is the question's attention on the full cache, which is only weakly tied to the annotated evidence (median 1.20 < 2).
- 20 videos, 2B, LVBench only, memory at the end of the video only; attention, not answers.
