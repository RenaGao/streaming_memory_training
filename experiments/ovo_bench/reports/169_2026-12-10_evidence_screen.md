# ovo-169 Does the memory keep the questions' evidence seconds? Matched seconds and an even spread in time (T016 step 1, 2026-12-10)

## Setup
- Ticket T016 (#18); Bryan 2026-12-10: "please proceed". CPU only; offline diagnostic (uses LVBench evidence annotations).
- Input: T009 log (ovo-166, `results/r166`, 2B, 20 LVBench videos); 224 questions with a span <= 120 s. Unit = (video, store layer,
  KV head), 120 units. Memory at the end of the video (questions are read at the end), median 14,388 tokens per unit; image tokens
  only; seconds still in the recent window at the end are left out (always kept).
- Measures: kept >= 1 (>= 4) = share of a question's evidence seconds with at least 1 (4) image tokens in memory; matched = same for
  non-evidence seconds of the same video, same age decile and frame-change tercile; gain = kept - matched. Per video = mean over
  units and questions; mean over videos; 95% CI by video-level bootstrap.
- Memories (same size per unit; replayed with an166r.py code): current score (logged), random keep, even spread in time (random /
  by current score inside each second), T012 rules, fixed windows 1/2/4 s.
- Script `ovo_bench/an169.py`; output `results/r166/evidence_screen.json`. Jobs: one-video tests (interactive; recent-window seconds
  removed after the first, rules unchanged), CPU 36567514 (COMPLETED). Replay check: min 0.99997, pass.

## Results (an169.py, printed table)
| memory | kept >= 1 | matched | gain [95% CI] | kept >= 4 | matched | density ev/other | top-5 cells | text share |
|---|---|---|---|---|---|---|---|---|
| current score | 0.601 | 0.545 | +0.056 [+0.026, +0.087] | 0.315 | 0.268 | 1.355 | 0.117 | 0.160 |
| random keep | 0.943 | 0.948 | -0.005 [-0.014, +0.003] | 0.495 | 0.504 | 0.996 | 0.053 | 0.087 |
| even spread, random inside | 0.998 | 0.997 | +0.001 [-0.000, +0.002] | 0.509 | 0.512 | 1.001 | 0.053 | 0.087 |
| even spread, by score inside | 0.916 | 0.907 | +0.009 [-0.004, +0.023] | 0.382 | 0.364 | 1.068 | 0.141 | 0.352 |
| rank settles | 0.610 | 0.541 | +0.069 [+0.034, +0.104] | 0.342 | 0.273 | 1.337 | 0.114 | 0.143 |
| half-life | 0.628 | 0.565 | +0.063 [+0.035, +0.094] | 0.329 | 0.279 | 1.314 | 0.109 | 0.151 |
| per head | 0.602 | 0.544 | +0.057 [+0.023, +0.090] | 0.325 | 0.272 | 1.312 | 0.118 | 0.155 |
| fixed 1 s | 0.639 | 0.579 | +0.060 [+0.026, +0.095] | 0.359 | 0.290 | 1.265 | 0.127 | 0.151 |
| fixed 2 s | 0.623 | 0.558 | +0.066 [+0.031, +0.098] | 0.354 | 0.283 | 1.300 | 0.123 | 0.149 |
| fixed 4 s | 0.609 | 0.545 | +0.064 [+0.031, +0.094] | 0.331 | 0.274 | 1.311 | 0.118 | 0.151 |

Differences in evidence seconds kept (>= 1): current - even spread -0.397 [-0.445, -0.348]; current - random -0.342 [-0.384, -0.298];
spread by score - spread random -0.082 [-0.120, -0.048]; rank settles +0.009 [-0.016, +0.037], half-life +0.028 [+0.016, +0.039],
per head +0.001 [-0.013, +0.014], fixed 1 s +0.038 [+0.009, +0.068], 2 s +0.022 [-0.004, +0.048], 4 s +0.008 [-0.006, +0.022] vs current.

| Rule (written before) | Decision |
|---|---|
| current score keeps evidence seconds above matched (gain >= 0.05) | True (+0.056) |
| current score vs even spread | spread keeps more |
| to a question-answering test (gain >= 0.05 and kept >= even spread) | none |

## Verdict
Diagnostic. The score keeps evidence seconds slightly above seconds of the same age and frame change, but it concentrates the memory
in fewer seconds and keeps 40 points fewer evidence seconds than an even spread of the same size. Window rules move this by 0-4 points.

## Limits
- Seconds, not tokens: covering a second does not mean the useful tokens are kept (random keep covers more seconds here but answered
  79 fewer questions than the current score in ovo-150). Step 2 (question attention per token) addresses this.
- 20 videos, 2B, LVBench only, memory at the end of the video only.
