# T004 — Scoring-window sweep on Qwen3.5-2B (full LVBench)

Status: **In progress by Bryan (with Claude)**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Must** · Category (token life cycle): **LC3 first-impression window**
Stage: **approved by Bryan 2026-12-04; streams changed 2026-12-08 (11 streams, ≈ 59 GPU-h, approved by Bryan); smoke 36468125 passed 2026-12-08 (all checks; per-token windows 2.4 / 3.3 / 5.3 s); independent review not done; full run 36506538 (array 0-35) queued 2026-12-09, at Bryan's request before T014 (ovo-167) reports. T014 (ovo-167) found no read-code bug: answers stand; report order-averaged accuracy next to the original order. Part 19 preempted 2026-12-10, resubmitted as 36600774.** Experiment id: **ovo-162** (claim it in
`experiments/RUNNING.md` before submitting). Proposer: Bryan (with Claude). Evaluation only, no training. Follow-up on 9B: T005.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** When a token's score stops counting matters: a window of a few seconds after arrival picks better tokens than scoring on
arrival alone, than scoring by the newest frames only, and than counting past the recent window.
**Why run it.** It is the paper's central question; the current ~10 s window was never compared with any other.
**Expected.** Own chunk only and rescore-by-newest clearly below the current method (they ignore later frames, or ignore the first
seconds); 2–8 s within ~1–2 points of the current method; 16 s slightly below it (early dropping and older-token bias, as in ovo-155).
| Outcome | Meaning | Action |
|---|---|---|
| a short window (1–4 s) beats the current one, interval excludes 0 | the first seconds carry the signal; a new default X | T005 on 9B with it |
| 2–16 s all within the interval of the current one, own chunk clearly lower | later frames matter, but how long they count does not | the claim becomes "a short look-ahead suffices"; fixed-length X ends here; token-dependent X (T009b) must beat this plateau |
| own chunk only ≈ current | attention from later frames adds nothing over arrival | the "later use" premise fails; humans decide |
| accuracy rises up to 16 s | longer is better; the limit is the recent window | re-open store-time scoring with T009's caution; humans decide |
| a per-token rule beats the fixed window nearest its mean length (rank settles vs `w2`, half-life vs `w2`/`w4`, per head vs `w4`), interval excludes 0 | which token gets which length matters | per-token X becomes the method's window; T005 on 9B with it |
| per-token rules ≈ the fixed window of their length | only the average length matters | fixed X; T009/T012's per-token idea ends here |
| `sum` (H2O-style) ≥ `base`, interval excludes 0 | a fixed first-impression window is not needed; never freezing the score is at least as good | the paper's window claim does not hold on 2B; humans decide |
| `sum` < `base` (expected) | freezing after a short look beats H2O-style accumulation in streaming | the H2O comparison line for the paper |
| other video ≈ own video | content not used | stop, as in T003 |
**Not measurable.** If differences are within ~1 point, they are below rerun noise; report counts and intervals, do not pick a winner.

## 1. Why (proposer's explanation)
The paper's main contribution is now the design of the scoring window: how long after a token arrives its attention from later frames
counts toward its score. The current draft uses one window (about 10 s, until the token leaves the recent window) and says in §5.2 and
Limitations that scoring on arrival alone, other window lengths and a raw running sum are untested. This sweep is the direct test, and it
is the reference that every dynamic-window idea must beat. It runs on 2B, where all ablations of Table 2 live, at half the 9B cost.

## 2. Prior check (AGENTS.md §4.1)
- ovo-155 (2B, same job): Later-Use Memory 688; accumulate and divide by age 496; accumulate with 300-s half-life 600.
- ovo-06 (9B, older store): divide by age −9.0; half-life −2.3. Rank correlation with later attention 0.325 (9-s score), 0.486 (60 s).
- No run has varied the window length itself, scored on arrival only, used a raw running sum, or rescored against the newest frames.
- The 2B other-video control (dropped as a separate ticket on 2026-12-04) rides on this job's base stream.
- `check_loop.py` output: to paste here before submitting.

## 3. Hypothesis
A short first-glance window keeps more answer evidence than scoring on arrival, scoring with the newest frames only, or accumulating
over the whole stream: accuracy peaks at a window of a few seconds. Falsified by a flat curve or one that rises toward either end.
Controls inside the job: all rows share layout, size, seed and stream; the other-video read checks that the base store carries this
video's content. Tests the premise "when a token is scored matters".

## 4. Settings
Qwen3.5-2B (`MEMC_MODEL`), frozen; 2 fps, 1-s chunks; M = 8,192 incl. recent window 1,024; Later-Use Memory layout (layers 3/7/11 at 2x,
15/19/23 prefix + recent window); top-k per (layer, KV head). Full LVBench, 103 videos, 1,549 q; 4 option orders, original order main.

| Stream | Attention that counts toward a token's score |
|---|---|
| `arrival` | own 1-s chunk only |
| `w1`, `w2`, `w4` | later chunks up to 1 / 2 / 4 s after arrival (doubling grid, inside the recent window; `w8` dropped 2026-12-08: identical to `base`, ovo-166) |
| `base` (Later-Use Memory) | all of it while in the recent window (exactly 8 s, ovo-166) — the paper's method; carries the other-video read |
| `w16` | as base, plus stored entries keep adding until 16 s (the only window past the recent window) |
| `rank_settles`, `halflife`, `per_head` | per-token windows from T009/T012 (T009b folded in, 2026-12-08): attention at ages 1–8 s is kept while the token is in the recent window; when it leaves, the rule sets its window (rank among its own second settles / 2 s below half its own peak / a fixed length per layer and KV head from the first 20% of the video) and the score is the attention summed over it, then frozen |
| `sum` | H2O-style raw running sum: everything the token gets while in the cache (recent window and store), never frozen or normalised (added back 2026-12-08) |
| `rescore` | newest chunk only, replacing the old score each step (LiveVLM-style timing) |

Known limit: in `w16`, a token is ranked at the 10-s cut-off on part of its window and can be dropped before it ends; stored tokens
younger than 16 s compete with part of their score. `w16` vs `base` shows how much counting past the recent window adds.

Grid changed 2026-12-05 (Bryan): from 1, 3, 30 s + raw running sum to the doubling grid 1, 2, 4, 8, 16 s. Reasons: attention to a token
falls off roughly exponentially, so doubling steps test equal relative changes; 30 s had no measured basis (taken from the paper's
to-do list) and suffers most from early dropping; the running sum was thought to be known to hurt. The running-sum mode stayed in the code for the smoke check only.
**Correction and change 2026-12-08 (Bryan):** that reason was wrong: ovo-06 (9B) and ovo-155 (2B: sum / age 496, half-life 600 vs
688) ran only normalised or decayed sums; the raw, unnormalised running sum that H2O uses was never run on questions. It is added
back as the stream `sum` (the H2O-style baseline reviewers will name). Expected: below `base` (a dropped token cannot keep adding, so
older stored tokens lead), but less than sum / age. The smoke check `w_inf_eq_sum` now compares a w100000 stream with this stream. T012 simulates the grid on the T009 log
first; points that rank tokens almost like `base` (top-half overlap ≥ 0.95) may be dropped before the GPU run.

## 5. Code and commands (`experiments/ovo_bench/`)
- `m162.py` = `m161.py` + window modes; `m162s.slurm` (smoke: shortest video, 3 q, `results/r162_smoke/`); `m162.slurm` (36 parts, 2.5 h).
- Before `sbatch`: `mkdir -p results/r162/logs`. Depends on T003's other-video code: smoke T003 first or together.

## 6. Checks before the full run
1. Smoke `CHECK`: `<rule>_hist_maxrel` ≤ 1e-5 for the three per-token rules (their per-age log summed over the whole life equals the
   base score); `sec.win_<rule>` near the T012 replay (rank settles 2.4, half-life 3.3, per head 5.0 s); `stream150_base_eq_stream100` true; `C_zero_bias_eq_base` 3/3; `other_self_eq_base` 3/3; **`w_inf_eq_sum`** true
   (a window of 100,000 s reproduces the raw running sum bitwise; both run on the first video only, as a check of the window mask).
2. Independent code review against `m156.py` / `m155.py` (needs a human to start it).
3. `base` should land near ovo-155/156 base (688 / 1,549); a gap above ~2 points means something changed.

## 6b. Riders added 2026-12-05 (no extra GPU)
- T010: every stream writes `<video>.store.npz` (second of every entry in memory at question time); analysis `an_evkept.py`.
- T011 step 1: a read-only hook records the base stream's question attention per second of memory (`<video>.qatt.npz`);
  analysis `an_qatt.py`. Extra smoke check `qcap_read_eq` = all smoke questions (same letter scores with and without the hook).

## 7. Resources
About 5.4 GPU-h per stream (ovo-155: 26.81 GPU-h for 5 streams) × 11 ≈ **59 GPU-h** (history: 7 streams 38 GPU-h; 2026-12-05 grid change 8 streams 43; 2026-12-08 `sum` added, `w8` dropped, T009b's three
rules added as streams = 11). **Above the 50-h plan limit: approved by Bryan 2026-12-08 (option B: rules inside this job so each is compared
with the fixed windows in one run; T009b's separate random-length streams are replaced by the fixed windows of similar length, `w2`/`w4`).** Above 20: approved by Bryan 2026-12-04; (superseded 2026-12-08, see above) T009b streams (if any) add ≈ 5.4 each and need a new approval.

## 8. Deliverables
Report `reports/162_<date>_window_sweep_2b.md`, ledger row; table rows = streams, accuracy, base minus row [95% video-level bootstrap],
flips each way, and the same split by video length (input for the stream-age idea); paper §5.2 and Limitations updated.
