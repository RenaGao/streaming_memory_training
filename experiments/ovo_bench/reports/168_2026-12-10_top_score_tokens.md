# ovo-168 What the highest-scoring tokens are, and where their score comes from (T015, 2026-12-10)

## Setup
- Ticket T015 (#17); Bryan 2026-12-09: "please proceed". CPU only, no GPU, no questions read. Rules in `tasks/T015_top_score_tokens.md` §2,
  written before the run.
- Input: the T009 log (ovo-166, `results/r166`, Qwen3.5-2B, Later-Use Memory stream, 20 LVBench videos). Unit = (video, store layer,
  KV head): 120 units. Tokens = those that left the 8-s recent window (prompt prefix and last 8 s excluded). Groups by the token's
  later-use score within its unit: top 1%, top 10%, 10-50%, bottom 50%. Median over units.
- Evidence: LVBench evidence spans <= 120 s (as ovo-29), all 20 videos have one; offline diagnostic (uses annotations).
- Script `ovo_bench/an168.py`; output `results/r166/top_score_tokens.json`. Jobs: one-video test (interactive), CPU 36527584 (COMPLETED).

## Results (an168.py, printed table)
All tokens: text share 0.087, same-spot share of score 0.086, evidence share 0.0438, AUROC of score for evidence (image tokens) 0.522.

| group | text | text before / after frame | top-5 cells | border | score at age 1 s | ages 1-2 s | ages >= 5 s | same spot | 3+ near copies | frame change (x median) | first 10% | evidence enrichment |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| top 1% | 0.105 | 0.015 / 0.091 | 0.117 | 0.301 | 0.297 | 0.490 | 0.254 | 0.077 | 0.017 | 1.207 | 0.139 | 1.233 |
| top 10% | 0.171 | 0.121 / 0.041 | 0.094 | 0.318 | 0.306 | 0.501 | 0.253 | 0.084 | 0.122 | 1.095 | 0.103 | 1.139 |
| 10-50% | 0.143 | 0.134 / 0.008 | 0.069 | 0.366 | 0.320 | 0.511 | 0.259 | 0.089 | 0.210 | 1.005 | 0.094 | 1.022 |
| bottom 50% | 0.026 | 0.025 / 0.001 | 0.057 | 0.358 | 0.311 | 0.499 | 0.280 | 0.062 | 0.115 | 0.981 | 0.105 | 0.947 |

Median near-copy count (N9) is 0 in every group. Share of the top-1% tokens (layer 3, head 0) that are top 1% in all 6 units: 0.030.
Most common top-5 cells of the top 1% (cell id: units): 13: 83, 107: 27, 106: 23, 91: 22, 108: 22, 111: 20, 105: 20, 90: 20
(8 x 14 grid: cell 13 = top-right corner; 105-111 = bottom row, right half).

| Rule (written before) | Decision |
|---|---|
| marker / position tokens (top-1% text >= 3x all, or 5 cells >= 20%, or >= 30% top everywhere) | False |
| static-shot copies (top-1% N9 median >= 2x bottom half, or same-spot >= 3x all) | False |
| early-only (top-1% share of score at age 1-2 s >= 0.8) | False |
| evidence (top-10% enrichment >= 1.5 finds, <= 1.1 does not) | in between (1.139) |

## Verdict
Diagnostic. No rule fired: the top of the score is not marker text, fixed positions, static copies, or set in the first 2 s; its
timing matches the rest of the tokens. It finds evidence only weakly (top 10% 1.14x, AUROC 0.522).

## Limits
- 20 videos, one model (2B), LVBench only; the log covers only the 8-s window, not attention after it.
- Evidence spans are seconds, not tokens: every token of an evidence second counts as evidence, which dilutes per-token measures.
- The top-right corner (cell 13) shows up often (83 of 120 units) but below the 20% rule; not checked against what the frames show.
