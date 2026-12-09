# ovo-166 How attention to a token behaves in its first seconds, and which window rules change the memory (T009 + T012, 2026-12-09)

## Setup
- Tickets T009 (#3) and T012 (#8); Bryan 2026-12-05: "we should probably do this one as soon as possible". Measurement only: no questions, no training.
- Qwen3.5-2B, Later-Use Memory stream (current method), 20 LVBench videos at evenly spaced length quantiles. Per token and per
  (layer, KV head) of the 3 storing layers (3, 7, 11), the attention from each later chunk while the token is in the 8-s recent window,
  the frame change per chunk, near copies, and the chunk it was dropped. Unit = (video, layer, KV head): 120 units; 54,955,488 token logs.
- Scripts `ovo_bench/m166.py`, `m166s.slurm`, `m166.slurm`; analysis `an166.py` (T009 rules), `an166s.py` (surprise peak), `an166d.py`
  (score spread), `an166t.py` (keep cut), `an166r.py` (replayed memory, deciding). Outputs `results/r166/` under punim0478/bryan/smt_dev.
- Jobs: smoke 36093970 (import error, fixed), 36094007 (stream equals stream100 bit for bit; logged attention sums to the score, max rel.
  3.3e-07); run 36210037 (array 0-9, L40S, all COMPLETED). CPU analysis jobs 36270683, 36275363, 36275973, 36283885, 36285082.
- Independent review `reviews/166_review.md` (2026-12-06): no bug in the logs; analysis-side findings fixed before reading results.

## T009 results (an166.py, median over units)
| Question | Number | Rule (written before) | Decision |
|---|---|---|---|
| Recovery after a run below even share, within 3 s | run 1: 0.379, run 2: 0.230, run 3: 0.174 | ≤ 0.30 | close after 2 ages below even share |
| Fade window length | median 6.0 s, IQR 5.0 s; within-chunk share 0.686 | IQR ≥ 2 s and share ≥ 0.2 | per-token windows worth testing |
| Copies split attention? | own score with 3+ copies 1.43× median, no copies 0.82× | own < 0.5× no-copy and group ≥ 0.8× | no splitting: fade per token |
| Frame-change peaks vs closings | ratio 1.99; shifted control 95th pct 1.10; 119/120 units above | ≥ 1.5 and above control in ≥ half | surprise peak kept as a candidate |
| REFOCUS-style focusing | top-half overlap with current 0.997 | < 0.8 | left out |

## T012 screen: share of stored tokens in common with the current score (an166r.py, deciding)
Replay check (current score reproduces the logged drops): min 0.99997 → pass. Memory at the end of the video; 5-min average alongside.
| Rule | mean window | end: vs current | end: vs own shuffled lengths | 5-min avg vs current | decision |
|---|---|---|---|---|---|
| fade | 5.39 s | 0.990 | 0.760 | 0.981 | fails |
| half-life | 3.30 s | 0.784 | 0.671 | 0.828 | passes |
| rank settles | 2.42 s | 0.693 | 0.843 | 0.754 | passes |
| per head | 5.00 s | 0.877 | 1.000 | 0.905 | passes (head IQR 2.0 s) |
| other content | 8.00 s | 0.899 | 0.896 | 0.908 | passes |
| surprise | 6.48 s | 0.891 | 0.832 | 0.877 | passes |
| surprise or fade | 4.78 s | 0.889 | 0.704 | 0.875 | passes |
| fixed 1 / 2 / 4 / 8 s | — | 0.588 / 0.691 / 0.824 / 1.000 | — | 0.663 / 0.748 / 0.856 / 1.000 | 8 s dropped (= current) |
Selected (3 lowest): rank settles, half-life, per head → run as streams inside T004 (ovo-162).

Earlier cuts, same log: at the top half (an166.py §6, an166s.py) no rule passed (lowest: rank settles 0.900, half-life 0.923); at
the keep cut (top 7,168 by final score, an166t.py) 6 of 7 passed. Score spread (an166d.py): p99 = 10.91× median, max 73×; the top 1%
holds 0.090 of the total score, the top 10% 0.402.

## Verdict
Diagnostic. Attention to a token mostly fades within a few seconds; per-token window rules change what the memory keeps (up to 31% of
stored tokens differ), so three go to a question-answering test in T004. Whether any changes accuracy is decided there.

## Limits
- 20 videos, one model (2B), LVBench only; the log stops when a token leaves the recent window, so 16 s cannot be simulated.
- The deciding cut changed twice (top half → keep cut → replayed memory, all decided by Bryan before each run) after the first cut
  passed nothing.
- Each rule's shuffled-length copy differs from the current score about as much as the rule does (e.g. half-life 0.686 vs 0.784), so
  the screen shows the memory changes, not that the per-token timing itself matters; T004's fixed windows of similar length are the control.
