# T016 — Does the memory keep the questions' evidence seconds, compared with matched seconds and an even spread in time? (T009 log)

Status: **In progress by Bryan (with Claude): step 1 done (ovo-169, reports/169_2026-12-10_evidence_screen.md); step 2 next**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC5 stored memory (evidence screen)**
Stage: **approved by Bryan 2026-12-10 ("please proceed"); step 1 rules below written before the run.** Experiment id: **ovo-169**.
Proposer: Bryan (with Claude). Step 1: CPU on the T009 log (`results/r166`). Step 2: one GPU pass (≈ 2 GPU-h), run after step 1. Issue: #18.
Offline diagnostic: uses LVBench evidence annotations; nothing here may be used by a streaming method.

## 0. Why
ovo-168: the later-use score barely picks evidence (top 10% 1.14x, AUROC 0.522), but per-token measures are diluted because the labels
are seconds, not tokens. What matters for answering is whether the memory still holds something from each evidence second when the
question is read. Evidence also sits more often early in videos (ovo-31) and top-scored tokens arrive at larger frame changes (ovo-168),
so a fair comparison matches seconds on age and frame change. Before redesigning the window (idea A/B/C), the screen should say whether
the score keeps evidence better than plain controls; if an even spread in time keeps more, the problem is the score, not the window.

## 1. Prior check
T010 / T011 measure evidence in memory for T004 streams (store logs), with a random-span control, not matched seconds or an even
spread; ovo-29 / ovo-26 (closed: the score and 20-min use do not pick evidence entries); ovo-09 (closed: evidence retention by
description signal); ovo-31 (closed: evidence is biased to early positions). check_loop: ok (WARN: similar to ovo-168, ovo-166).

## 2. Step 1 measures (`experiments/ovo_bench/an169.py`, CPU)
Memory at the end of the video (questions are read at the end): stored tokens + the 8-s recent window; image tokens only. Per unit
(video, store layer, KV head) and LVBench question with a span <= 120 s:
- kept >= 1 (>= 4): share of the question's evidence seconds with at least 1 (4) image tokens in memory;
- matched: the same for non-evidence seconds of the same video in the same stratum (age decile x frame-change tercile), averaged over
  the evidence seconds; gain = kept - matched;
- density: image tokens per evidence second / per other second; top-5 cells share of the memory (fixed-spot check, chance 5/112).
Memories compared (same size per unit, replayed with the code of an166r.py): current score (logged), random keep, even spread in time
(each second the same quota; random inside the second / by the current score inside the second), T012 rules (rank settles,
half-life, per head) and fixed windows 1, 2, 4 s. Per video = mean over units and questions; mean over 20 videos; video-level bootstrap.
Check: replaying the current score reproduces the logged drops (>= 0.999).
Change after the one-video test (2026-12-10, before any full result; rules unchanged): seconds still in the recent window at the end
are left out of every measure (always kept, they made random keep look 3.8x denser on evidence); text share of each memory added.

## 3. Rules (written 2026-12-10 before the run)
| Question | Rule | Meaning |
|---|---|---|
| does the score keep evidence seconds? | current gain (kept >= 1 minus matched) >= 0.05 | yes; else the score keeps evidence no better than seconds of the same age and change |
| score vs even spread | CI of current - even spread (random inside) above 0 / below 0 / across 0 | below 0: an even spread keeps more evidence seconds: fix the score (or spread it) before the window |
| which rules go to a question-answering test | gain >= 0.05 and kept >= even spread (random inside); at most 2, highest gain first | none: no window rule is worth a QA run on evidence grounds |
Descriptive only: no QA run follows without the humans.

## 4. Step 2 (after step 1, ≈ 2 GPU-h): what the question reads, per token
One pass per video on the full cache (no memory limit) of the 20 logged videos, Qwen3.5-2B, 277 questions: per question, attention
from the question tokens onto every video token at the storing layers. Gives a per-token target ("tokens the question reads most",
within and outside the evidence seconds); step 1's memories are then scored on how many of those tokens they keep. Smoke check and
independent review before the run; rules written before it.

## 5. Deliverables
Report `reports/169_<date>_evidence_screen.md`, ledger row (diagnostic), comment on #18.
