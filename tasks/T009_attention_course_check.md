# T009 — How attention to a token behaves in its first ~10 s (measurement only, before designing X)

Status: **In progress by Bryan (with Claude): 20-video run 36210037 done; independent review done 2026-12-06 (`reviews/166_review.md`: no log bug, no rerun); screens run (T012); report 166 still to write**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Must (run first)** · Category (token life cycle): **LC3 first-impression window**
Stage: **approved by Bryan 2026-12-05 ("we should probably do this one as soon as possible"); scripts written, not yet smoke-tested.**
Experiment id: **ovo-166** (claim it in `experiments/RUNNING.md` before submitting). Proposer: Bryan (with Claude). No training, no questions.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** Attention to a token after arrival has a course of its own: it fades at different times for different tokens (even within one
chunk), smoothly enough to read, and is not mostly split among near copies.
**Why run it.** Attention fade and every token-dependent X rest on these three guesses; about 2 GPU-h decide whether ~30 GPU-h of T009b
is worth spending.
**Expected.** Attention drops fast (most tokens below even share within 2–4 s), with some noise; lengths differ between tokens; copies
take part of the attention in static scenes.
| Outcome | Meaning | Action |
|---|---|---|
| all three guesses hold | per-token X is well defined | T012 screen → T009b |
| attention too noisy (no k ≤ 3 passes) | a per-token close time cannot be read reliably | no attention-fade stream; T004's fixed grid answers the window question |
| lengths do not differ | fade is just a fixed window | no T009b fade stream; T004 covers it |
| copies split attention | fade per token would punish long looks | fade on groups of near copies, or own half-life (T012) |
Every outcome removes or shapes a GPU run, and the curves are a paper figure (§3 motivation).

## 1. Why (proposer's explanation)
The paper is being reframed around the **first-impression window**: a token's score is the attention it gets from the moment it
arrives until a point set by a function X. Today X = "until the token leaves the recent window" (~10 s). The first candidate for a
better X is **attention fade**: each token's window closes when the attention it gets falls below an even share. That rule rests on
three guesses nobody has checked:
1. attention to a token falls off smoothly rather than jumping around (else one dip closes the window too early);
2. near-identical copies of the same thing (a static shot gives a new copy every 0.5 s) do not split the attention between them
   (else a long look scores low, the opposite of the idea);
3. window lengths actually differ between tokens, also within one chunk (else attention fade is just another fixed window).
This run logs the attention each token gets in each second and answers all three before any GPU time goes into question answering
(T009b). Two parked ideas are checked from the same log at no extra cost: frame-change ("surprise") peaks and REFOCUS-style focusing.

## 2. Prior check (AGENTS.md §4.1)
- No earlier run logged attention per token per second. ovo-155 (2B: score keeps adding in the cache, divided by age / halved every
  300 s) and ovo-06 (9B: the same) changed the score without measuring its course; both lost to the current score.
- REFOCUS (Fan, Gao, Jiang; EMNLP 2026): keeps only attention above half an even share, renormalised; ~82% of entries fall below it.
- Selection between heads shared vs per head: ovo-66 (9B), ovo-157 (2B): per head kept, so all logs here are per (layer, KV head).
- `check_loop.py` (direction "attention dynamics within the first-impression (scoring) window", level 4, new evidence given):
  no FAIL; WARN 8/10 of the last attempts are in direction 细节库留存方式 (retention of the detail store) and 10/10 are level 1.
  This run is a level-4 measurement, which is the step the warning asks for. Similarity (proposal = header lines + §1–§3 of this
  ticket): WARN 0.11 ovo-134 (KV pooling at eviction pilot), 0.11 ovo-135 (Vript projector), 0.10 ovo-115 (full KV vs bounded by
  size); none measures attention over time. As a diagnostic, this run does not count toward any direction's streak.

## 3. Hypothesis
Attention a token gets after arrival has a course specific to the token: it differs between tokens of the same chunk and does not
mostly fall on the token's near-identical copies. Controls: (a) closings at frame-change peaks are compared with the same peaks
shifted at random in time (200 shifts); (b) the copy effect is read from both a token's own score and the score summed over its group
of near copies, which separates "copies split attention" from "static content gets little attention". Tests: the premise of a
per-token X; no change to the method.

## 4. Settings
- Qwen3.5-2B, frozen; 2 fps, 1-s chunks (~100–112 tokens); M = 8,192 per full-attention layer incl. recent window 1,024; Later-Use
  Memory layout (store in layers 3/7/11 at 2x; 15/19/23 prefix + recent window); same seeds as T004.
- 20 LVBench videos at evenly spaced length quantiles (shortest to longest); base stream only; nothing answered. Doubled from 10
  on 2026-12-05 (Bryan): tokens per video are plentiful, but the rules are read per (video, layer, KV head) unit and video content
  varies (static vs busy scenes); 20 videos give 120 units instead of 60 for about 1 GPU-h more.
- Logged per store layer, KV head and token: attention in each chunk at ages 1–16 s, even share per chunk, attention from the same
  frame cell, REFOCUS-style score (α = 0.5), score at exit, nearest earlier key (pre-RoPE cosine) and count of copies above 0.9 / 0.8,
  chunk of removal from the store; per chunk a frame-change value (1 − cosine of keys at the same cell, previous chunk).

## 5. Decision rules (fixed before the run; `an166.py` prints each)
| Question | Rule | Then |
|---|---|---|
| Smooth or jumpy? | smallest k ∈ {1,2,3} for which runs of k seconds below even share recover within 3 s in ≤ 30% of cases | X closes after k seconds in a row below even share; none → attention is too noisy, stop T009b |
| Lengths differ? | IQR of window lengths ≥ 2 s **and** ≥ 20% of their variance lies within chunks | per-token windows; else per chunk or drop attention fade |
| Different ranking? | top-half overlap of the fade score with the current score < 0.9 | worth testing in T009b; else T009b unlikely to change answers |
| Copies split attention? | own score of tokens with ≥ 3 near copies < 0.5× those with none, **and** group score ≥ 0.8× | fade on groups of similar tokens; else per token |
| Surprise peaks? | closing rate at peaks ≥ 1.5× elsewhere **and** above the shifted control's 95th percentile in ≥ half the units | keep as X candidate; else drop |
| REFOCUS? | top-half overlap < 0.8, **or** early-stream inflation > 1.5 that REFOCUS brings below 1.2 | add as a scoring variant in T009b; else leave out |

**Clarified 2026-12-07 after the independent review (`experiments/ovo_bench/reviews/166_review.md`), before reading the 20-video
results:** recovery in rule 1 is pooled over all runs; a unit is (video, layer, KV head) for every rule incl. surprise peaks; "near
copies" = the token's group, i.e. chains of best earlier matches with cosine > 0.9 (only the best match is logged, so groups are an
approximation, and copies inside the same chunk are not searched); "3+ copies" is a median over tokens; per-head windows differ if
the IQR across (layer, KV head) of their median length over videos is ≥ 2 s; "other content" is tested within the recent window only.

## 6. Code and commands (all in `experiments/ovo_bench/`)
- `m166.py` = `m164.py` stream code, base stream only, + logging (draws no random numbers; the query sampler is copied verbatim to
  also return which tokens were sampled). Output `results/r166/<video>.npz` + `.json`.
- `an166.py` (CPU): prints the five tables and decisions, writes `summary.json` and four figures. Tested on synthetic logs.
- `m166s.slurm` (smoke: shortest video, outputs `results/r166_smoke/`), `m166.slurm` (10 parts × 2 videos, 1.5 h each).
- Before `sbatch`: `mkdir -p results/r166/logs`.
- Runs under **punim0478** (Bryan's project; no punim2888 access): checkout `/data/gpfs/projects/punim0478/bryan/smt_dev` (dev),
  model and Python env from `bryan/T001`. Submit from `experiments/ovo_bench` with `SMT_ROOT=<checkout> MEMC_MODEL=<model> SMT_PY=<python>
  sbatch --export=ALL -A punim0478 --qos=publicgpu -p gpu-a100-short,gpu-h100,gpu-l40s,gpu-a100,gpu-l40s-preempt,gpu-a100-preempt -o <checkout>/experiments/ovo_bench/results/r166/logs/<name>_%j.out <script>`
  (for the array: `-o <checkout>/experiments/ovo_bench/results/r166/logs/m166_%a_%A.out`). `--qos=publicgpu` is needed for the
  preempt queues (the default `publicgpu-xshort` is refused there). Preempt queues start far sooner for punim0478 (fair-share 0.012);
  a preempted part is requeued and skips finished videos. 2026-12-07: run 36210037 moved to these settings with `scontrol update`.

## 7. Checks before the full run
1. Smoke `CHECK` line: `stream166_eq_stream100` true (stored keys and values bit for bit); `max_age_in_window` ≤ 16;
   `A_sum_eq_U_maxrel` < 1e-4 (the logged per-second attention adds up to the stream's own score).
2. Independent code review (AGENTS.md §4.4): someone who did not write `m166.py` compares `stream166` with `m164.py` `stream150`
   (ret = 'score') and `memc3.queries`. Needs a human to start it.

## 8. Resources
About 0.05 GPU-h per video per stream at the T004 rate, plus logging overhead: **≈ 2 GPU-h** in all (10 × ≤ 1.5 h limit). Disk: up to ~0.3 GB per hour of video before compression (float32 per-second attention), ≤ ~4 GB in all.

## 9. Deliverables
Report `reports/166_<date>_attention_course_first_impression.md` with the five tables, the four figures and the decisions; ledger row
(diagnostic, `control_other` = shifted peaks / group score); then the fixed X rule written into the T009b ticket (attention fade +
random-length control, per token and per (layer, KV head) unless a rule above says otherwise, inside the T004 job, ≈ 11 GPU-h).

## 10. Decisions still open
- ~~Who starts the independent code review.~~ Done 2026-12-06 (`experiments/ovo_bench/reviews/166_review.md`).
