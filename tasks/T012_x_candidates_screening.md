# T012 — Exploratory: screen new first-impression window rules (X) on the T009 log before any full run

Status: **Done (ovo-166, 2026-12-09): report `experiments/ovo_bench/reports/166_2026-12-09_attention_course_first_impression.md`; rank settles, half-life, per head run in T004**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC3 first-impression window**
Stage: **exploratory, approved by Bryan 2026-12-05 ("keep this as explorative tickets, which need to run some analysis first before
full scale run").** Analysis written into `an166.py` (section 6), tested on synthetic logs. No GPU of its own: runs on the T009 log.
Group: LC3 first-impression window. Proposer: Bryan (with Claude).


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** Some token-dependent windows (fade, own half-life, rank settles, per head, other content) rank tokens differently from the
current window and from random lengths, so they could keep different tokens; and some fixed grid points rank tokens like the current one.
**Why run it.** To spend T009b GPU only on rules that can change what is stored, and drop T004 grid points that cannot.
**Expected.** Fade and half-life overlap ~0.8–0.9 with the current score; 8 s overlaps ≥ 0.95.
| Outcome | Meaning | Action |
|---|---|---|
| no rule passes | token-dependent X keeps the same tokens as some fixed window | no T009b (saves ~30 GPU-h) |
| 1–3 rules pass | they change the ranking for a token-specific reason | T009b streams in the T004 job, each with a random-length control |
| a grid point ≥ 0.95 | it would keep almost the same store as the current window | drop it from T004 |
Overlap is not accuracy: passing only earns a GPU test.

## 1. Why
Attention fade is not the only way to set X. Four new rules may fix its weak spots. Simulating them on the per-second attention log of
T009 shows, at no GPU cost, which ones change what the store keeps; only those go to a question-answering run (T009b).

| Rule | Window closes when | Intuition / fixes |
|---|---|---|
| fade (T009) | 2 s in a row below the even share | the model stops looking at it |
| own half-life | 2 s in a row below half of the token's own peak so far | relative to the token itself, so near copies that split attention do not close it early |
| rank settles | the token's rank among its own chunk stops moving (< 5 percentile points) for 2 s | the score only exists to rank; stop once the rank is decided |
| per-head timescale | a fixed length per (layer, KV head) = median fade length of tokens in the first 20% of the video | heads look back over different spans; set online from early tokens |
| surprise peak (added 2026-12-07, after T009 rule 4 passed; screened by `an166s.py`) | at the first frame-change peak at least 3 s after arrival (peak = chunk whose frame change is in the video's top 10%, as in T009 rule 4); variant "surprise or fade": whichever comes first | a new scene takes over what the model looks at, so attention after it no longer reflects the token's first impression |
| other content | never (full life), but attention from the same frame cell is left out | "do other moments look back at it?" rather than "is the scene static?" (approximation: same cell only, not all near copies) |

## 2. Screening rule (fixed before the run; `an166.py` prints it)
A rule is a candidate if its scores keep a top half that overlaps < 0.9 with the current score's top half (it changes the ranking) and
< 0.9 with its own random-length control (lengths shuffled across tokens, same distribution: which token gets which length matters).
Per-head timescale instead needs the head lengths to differ (IQR ≥ 2 s across (layer, head) units). At most the 3 candidates with the
lowest overlap go to T009b, each with a random-length control. Overlap does not measure accuracy: only T009b does.

**Surprise peak (added 2026-12-07, before its screening).** Same two tests and thresholds as above (< 0.9 vs current, < 0.9 vs its own random-length control). Its lengths are equal within a chunk (peaks are per chunk), so the random-length control shuffles them across tokens of all chunks. It goes to T009b only if it passes both; then it counts within the at-most-3 limit.

**Screening cut changed to what memory keeps (decided by Bryan 2026-12-07, after the top-half screen; written before the rerun).**
The top half (204,000 of a typical 408,000 tokens) mostly compares tokens that are dropped anyway: memory keeps 7,168 per layer
(8,192 minus the 1,024-entry recent window), about 1.8% of a video's tokens (0.8-3.6%). The descriptive run `an166d.py` showed
rankings differ much more at that cut (fixed 1 s: 0.84 at the top half, 0.56 at the keep cut). From now on the screen uses
**the top 7,168 / (tokens of the unit)** of each score, per (video, layer, KV head), median over units (`an166t.py`):
- test 1: overlap with the current score < 0.9 (it would replace at least 1 in 10 stored tokens);
- test 2: overlap with its own shuffled-length copy < 0.9 (which token gets which length replaces at least 1 in 10 stored tokens);
- per-head timescale: unchanged (head lengths IQR >= 2 s); T004 grid: a point with overlap >= 0.95 may be dropped;
- at most the 3 lowest overlaps go to T009b, each with a random-length control there. Chance overlap at this cut is ~0.02, so test 2
  is easier to pass than at the top half; T009b's random-length control on questions is what decides, not this screen.
Printed alongside, for reading only: the fixed window with the rule's mean length (if a rule keeps nearly what that fixed window
keeps, T004 already tests it). The top-half results above stay in report 166 as run.

**Screen on the replayed memory (decided by Bryan 2026-12-07; written before the run; replaces the keep-cut screen above as the
deciding screen).** The top-7,168-by-final-score cut ignores that memory fills over time, drops tokens chunk by chunk, and never takes
a dropped token back. `an166r.py` replays that process for each rule, per (video, layer, KV head): each chunk, the tokens leaving
the recent window compete with the stored ones and the top N stay, N = the number stored after that chunk in the logged run.
- check first: replaying the current score must reproduce the logged removal chunk (`DROP`) for >= 99.9% of tokens in every unit
  (ties may differ); otherwise the replay is wrong and nothing is decided;
- **decides:** memory at the end of the video (LVBench questions are read from the final memory, `m164.py`): test 1 = share of
  stored tokens the rule has in common with the current score < 0.9; test 2 = in common with its own shuffled-length replay < 0.9;
  per-head: head lengths IQR >= 2 s; T004 grid point with >= 0.95 may be dropped; at most the 3 lowest go to T009b;
- **reported alongside, not deciding:** the same shares averaged over checkpoints every 5 min (300 chunks), counting only
  checkpoints after the current score has dropped its first token (before that every rule stores everything); this is what
  mid-stream questions (OVO-Bench style) would see;
- tokens: all tokens that left the recent window (the store's candidates), median over units.

**T004 grid (added 2026-12-05).** The same log gives the fixed windows of T004's doubling grid (1, 2, 4, 8 s). A point whose top half
overlaps ≥ 0.95 with the current score's ranks tokens almost like the current method and may be dropped from T004 before the GPU run.
16 s cannot be simulated (tokens are not logged once they leave the recent window) and stays in T004.

## 3. Limits
Overlap at the keep cut (top 7,168 by final score over the whole video) is a proxy for "what the store keeps": the real store drops
over time, so early tokens compete with fewer others; the real competition also includes stored
entries. Rules are simulated on the fixed log, so a rule cannot change what later tokens attend to (the cache it simulates is the
current method's).

## 4. Resources
**Outcome 2026-12-08:** the replayed-memory screen (`an166r.py`, job 36285082) sent rank settles, half-life and per head on. By Bryan's
choice (option B) they run as streams inside T004 (ovo-162), not as a separate T009b; the fixed windows `w2`/`w4` of the same job replace
the random-length streams as controls. No GPU (CPU analysis of the T009 log). The follow-up QA run was costed in T009b (≈ 5.5 GPU-h per extra stream on 2B LVBench).
