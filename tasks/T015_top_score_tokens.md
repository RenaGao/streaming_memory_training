# T015 — What are the highest-scoring tokens, and where does their attention come from? (T009 log, CPU)

Status: **Done (ovo-168, reports/168_2026-12-10_top_score_tokens.md)**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC2 scoring signal**
Stage: **approved by Bryan 2026-12-09 ("please proceed"); rules below written before the run.** Experiment id: **ovo-168**.
Proposer: Bryan (with Claude). No GPU, no training: CPU analysis of the T009 log (`results/r166`, 20 LVBench videos, 2B). Issue: #17.

## 0. Why
The later-use score is heavy-tailed (top 1% of tokens hold 9% of all score, max 73x the median; ovo-166), and on 9B the top-scored
entries were barely more often evidence than chance (0.131 vs 0.125, ovo-29). Before redesigning the window (idea A: count only after
the token's scene ends; B: close when the keep/drop outcome is settled; C: subtract expected attention), we need to know what the top of
the score is made of. If it is mostly marker text, fixed frame positions or near copies of a static shot, the fix is in what the score
counts, not how long.

## 1. What is measured (an168.py, per unit = (video, store layer, KV head), 120 units; median over units)
Tokens that left the recent window (prompt prefix and the last 8 s excluded), split by the token's score U within its unit:
top 1%, top 10%, 10-50%, bottom 50%. Per group:
- text share (not an image patch: per 1-s chunk 7 text tokens before the frame and 1 after), split before / after;
- frame position: share of the group's image tokens in the 5 most common cells (chance 5/112), and the share at the frame border
  (grid rows x cols from the video's aspect ratio);
- timing: share of U received at age 1 s, at ages 1-2 s, at ages >= 5 s;
- same spot: share of U from the same frame cell (SC / U); near copies at arrival (N9 = earlier tokens with cosine > 0.9);
- frame change at the arrival chunk (CHG / video median); position in the video (share in the first 10%);
- same token at the top everywhere: share of the top-1% tokens of (layer 3, head 0) that are in the top 1% of all 6 units;
- evidence: share of the group whose arrival second lies in any LVBench evidence span of that video (spans <= 120 s, as ovo-29),
  divided by the share for all tokens (enrichment); AUROC of U for evidence (image tokens). Offline diagnostic (uses annotations).

## 2. Rules (written 2026-12-09 before the run)
| Pattern | Rule (top 1% unless stated) | Meaning |
|---|---|---|
| marker / position tokens | text share >= 3x the all-token text share, or the 5 most common cells hold >= 20% of image tokens, or >= 30% are top 1% in all 6 units | the tail is attention that comes from position or format, not content: remove it from the score (redesign C) |
| static-shot copies | median N9 >= 2x the bottom 50%, or same-spot share >= 3x the all-token value | the tail is repeated content: count across scenes (redesign A) |
| early-only | share of U at age 1-2 s >= 0.8 | the score is set almost at once; window length matters little |
| evidence | top-10% enrichment >= 1.5: the score finds evidence; <= 1.1: it does not (as ovo-29) | — |
Descriptive only: no run follows without the humans.

## 3. Resources and deliverables
CPU only (sapphire, < 1 h). Report `reports/168_<date>_top_score_tokens.md`, ledger row (diagnostic), comment on #17.
