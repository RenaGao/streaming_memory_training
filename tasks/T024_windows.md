# T024 · Job 14 · Qwen3.5-9B LVBench window sweep

Status Incomplete · Priority High · LC3 first-impression window · ovo-192 · [GPU queue #20](https://github.com/RenaGao/streaming_memory_training/issues/20)

## 0. Question and decisions

Prior check. ovo-162 tested adaptive windows on 2B. The 2B advantage over Full KV and frequent fixed-position predictions limit extrapolation. ovo-182 (Job 4) evaluated 1 s, 4 s and the default on 9B, leaving adaptive scoring and the two outer controls below unresolved. ovo-173 changes voters, a separate intervention.

direction: LC3 first-impression window
level: 2
new evidence: The matched 9B timing results differ from 2B. We test whether choosing a score prefix per token or head improves 9B accuracy under the same fixed capacity.

Hypothesis. Rank stabilisation may preserve useful early attention better than a fixed two seconds. Compare each arm with a fresh default in the same job, and rank with w2 as a secondary control. This exploratory run is independent of the current writing deadline.

| Paired outcome | Decision |
|---|---|
| Gain over default with interval above zero | Report the setting and check across answer orders. Compare rank with w2 before attributing any gain to adaptation. |
| Interval spans zero | Report uncertainty. Do not claim equivalence or lower compute. |
| Interval below zero | Report the loss and keep the default. |
| Smoke or pairing fails | Stop, preserve evidence and diagnose before further use. |

## GPU execution

Estimated **56–68 H20 GPU-hours total** for Job 14 including smoke. One visible H20 per process, 120 GB host RAM per worker. Use the clean revision in #20, the Job 4 Qwen3.5-9B environment (Transformers 5.5.4), existing local model and LVBench media, experiments/ovo_bench/data/lvb_full_stream.jsonl and experiments/ovo_bench/r47_seed_index.json. Use separate checkouts for different revisions. All workers share the same absolute MEMC_MODEL and ACL_OUTPUT. Leave Job 13 on its own revision.

From the repository root, run one 180-second smoke on one GPU.

~~~bash
export SMT_ROOT="$PWD"
: "${MEMC_MODEL:?absolute local Qwen3.5-9B directory}" "${ACL_OUTPUT:?absolute shared output root}"
bash scripts/acl27/run14.sh smoke 0
~~~

Require exit 0, WINDOW14_CHECK PASS, GPU_DONE 14 smoke and $ACL_OUTPUT/<revision>/job14/passed.json. The smoke checks exact reference KV, recurrent and convolution states, four-order logits, eviction and capacity, adaptive score reconstruction and different final selections. Only then distribute **parts 0–31 inclusive** once each. Set P to the assigned integer and export the same environment on each worker.

~~~bash
export SMT_ROOT="$PWD"
bash scripts/acl27/run14.sh main "${P:?part 0 to 31}"
~~~

Each part runs the six policies sequentially on each assigned video. Require exit 0 and GPU_DONE 14 main for each. On preemption resume the same part and revision. Completed video JSON files are validated and skipped. Do not duplicate workers on a part. For a failed check or projected usage above 68 GPU-hours, pause and post logs, revision, GPU type, parts completed and hours used in #20.

Return the revision directory with logs/14_*, job14/smoke/, job14/passed.json and job14/main/ (103 JSON files). No NPZ files or scoring required. Include elapsed GPU-hours, parts, failures and retries. Do not include model weights or video files.

## Team analysis

All 103 videos, 1,549 LVBench questions, four cyclic orders. Use Job 4's 2 fps, one-second chunks, 8,192 average capacity, 1,024 protected positions, fixed prompt and four early storing layers at double share. Each policy gets the same seed and features. The score excludes arrival. No budget or protection change.

| Policy | Contributions |
|---|---|
| base | All subsequent votes through exit, typically about eight seconds. |
| w2 | Through age two. |
| w16 | Through age 16 only while still retained. No extended protection. |
| rank_settles | Stop before two consecutive changes in within-chunk percentile rank below 0.05. |
| halflife | Stop before two consecutive votes below half the running peak. |
| per_head | First 20% of the known video uses per-token fade below uniform share. Later tokens use the head's integer median fade length, minimum three, capped by lifetime. |

The last three reproduce m162.py, including the two-age grace period, end padding and retrospective prefix selection at exit. Report per-video mean counted seconds, then average across videos. Counts do not measure latency. Match IDs, labels and seeds. Preserve per-question logits and mapped predictions. Use original order as primary, four-order mean as sensitivity. Report variant minus within-job base, flips and paired 95% video-bootstrap intervals (10,000 draws, seed 27). Do not subtract the Job 4 baseline from new arms. Existing w1 and w4 stay paired with Job 4. No new own/other claim.

Team commands from the pinned repo root, using the returned job14 directory and local Job 4 main directory. The first command compares all six policies against the archived implementation on synthetic CPU inputs. The second validates the complete return and writes one JSON line per contrast and order metric. Wins and losses count questions with a higher or lower mean correctness for that metric.

~~~bash
PYTHONPATH=. python scripts/acl27/test14.py
PYTHONPATH=. python scripts/acl27/an14.py "$JOB14_DIR" "$JOB4_MAIN"
~~~

## Prior check output

~~~
groups: experiments/direction_groups.csv (11 groups); unmapped labels: {'scoring signal vs what the question reads': 1, 'LC6 question-time read': 5, 'second model family (Gemma 4)': 3, 'LC3 first-impression window': 1, 'evaluation, controls and diagnosis': 5}
ledger rows 261, attempts 207; columns direction/level: yes, bar_met: yes
ok   latest run of failed attempts (whole ledger): 1  ovo-190
BLOCK direction 'trained memory and modules': 14 failed attempts in a row (ms-30, ms-31, ms-33, ms-34, ms-42, ms-46, ms-47, ms-49, ms-50, ms-53, lvu-03, ms-55, ovo-58, ovo-59); no new proposal at level <= 3; go to level 4 or close it in closed.md
BLOCK direction 'LC4 ranking at the cut-off': 7 failed attempts in a row (ms-54, ovo-03, ovo-06, ovo-07, ovo-46, ovo-47, ovo-50); no new proposal at level <= 1; go to level 2 or close it in closed.md
BLOCK direction 'LC6 question-time read': 3 failed attempts in a row (ovo-178, ovo-177, ovo-190); no new proposal at level <= 4; go to level 5 or close it in closed.md
ok   direction 'LC5 stored memory': latest failed run 0
ok   direction 'text memory': latest failed run 0
ok   direction 'LC2 scoring signal': latest failed run 2
ok   direction 'evaluation, controls and diagnosis': latest failed run 0
BLOCK direction 'segment path': 8 failed attempts in a row (ovo-143, ovo-144, ovo-145, ovo-147, ovo-148, ovo-149, ovo-151, ovo-152); no new proposal at level <= 1; go to level 2 or close it in closed.md
ok   direction 'LC1 arrival and encoding': latest failed run 1
ok   direction 'LC3 first-impression window': latest failed run 1
ok   direction 'evaluation and controls': latest failed run 0
ok   direction 'scoring signal vs what the question reads': latest failed run 0
ok   direction 'second model family (Gemma 4)': latest failed run 0
WARN 7/10 of the last attempts are level-1 component changes
proposal: direction 'LC3 first-impression window', level 2, new evidence: given
WARN similarity 0.22  ledger ovo-162 (current window kept (no window or per-token rule beats it; all within ~1 point); rescore killed; sum and half-life below base in original order; own chunk only ties current on 2B: later-use premise not shown on 2B, humans decided 2026-12-24 to test it on 9B (ovo-163)): T004: scoring-window sweep on Qwen3.5-2B (11 rules for which
WARN similarity 0.20  ledger ovo-176 (kept on a second model family: frozen score and per layer / KV head selection; last owning layer needs no store (no loss, not a gain); the Qwen layout rule 'first half at 2x' does not transfer; equal budget per owning layer is the best layout tested on Gemma): gemma-2: which parts of the Later-Use Memory design carry ov
WARN similarity 0.17  ledger ovo-173 (salience votes: no gain, not measurable; top-25% voters killed (below today and below random voters); today's equal votes kept, no method change): T018: salience-weighted votes for the later-use score on Qwe
~~~
