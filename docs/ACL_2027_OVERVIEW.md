# One Glance, a Thousand Frames: First-Impression Memory for Streaming Models

**ACL 2027 · Collaborator briefing · 26 December 2026 · `dev` at `a895be3`**

[Paper outline](#paper-outline) · [Evidence](#evidence) · [Compute](#compute) · [Experiments](#experiments) · [Handoff](#handoff)

A video assistant may have seconds to judge a detail it will be asked about an hour later. We let each visual token collect attention from the chunks immediately after it appears, then freeze its score. The token can still lose its place to a stronger candidate. **The observation window limits how long a score can change, not how long the token can survive.**

The working title refers to the short observation window. **First-Impression Memory** is the proposed method name. Search for **Later-Use Memory** or `base` in the code and reports. The proposed title and claims remain subject to Bryan and Yue's agreement.

> **Start here.** Audit the provisional 9B LVBench results and prepare the controlled timing comparison. The [GPU runbook, §5a](../tasks/GPU_HANDOFF_2026-12-23.md) still marks Job 4 **not ready**. The revised variants below are proposals. This overview does not authorise a launch or replace the runbook.

| Decision or deliverable | Current state | Next action |
|---|---|---|
| 9B main result, [T003 / #5](https://github.com/RenaGao/streaming_memory_training/issues/5) | Two partitions reported in the paper plan. No final ovo-161 ledger row | Reconcile IDs and predictions, then publish the report and ledger entry |
| Job 4, ovo-182, [handoff #20](https://github.com/RenaGao/streaming_memory_training/issues/20) | Planned. The runbook and proposed variants differ | Agree on the list, update the ticket and runbook, review the code and pass the smoke checks |
| Collaborator GPUs | **160 GPU-hours requested in the plan** for P0 and P1. Approval and throughput unconfirmed | Confirm the whole allocation, hardware, wall-time limits and workers before scheduling |
| Manuscript | Sections 1–3 and completed QA results can be drafted now | Freeze evidence on **31 Dec**, aim to submit **3 Jan** ahead of the [4 Jan ARR deadline](https://aclrollingreview.org/dates) |

## Paper outline

The central comparison changes **which observations count** for one surviving token. Here each column is a chunk. The three-chunk window is illustrative.

```text
                          arrival                 current scene
                             t   +1  +2  +3  +4  +5  +6  +7
Arrival only                 X    .   .   .   .   .   .   .
First-impression window      .    X   X   X   .   .   .   .   score freezes after +3
Running sum                  .    X   X   X   X   X   X   X
Newest chunk rescores        .    .   .   .   .   .   .   X   moves with the stream
```

The frozen model sees each chunk once. The prefix and most recent 1,024 tokens stay protected. In the reference policy, only later queries vote. On exit, candidates compete with older entries by fixed score, separately per storing layer and KV head. QA uses an average budget of 8,192 entries per full-attention layer. Qwen3.5-9B uses layers 3, 7, 11 and 15 for older entries. Gemma 4 E4B splits storage equally among KV-owning layers 5, 11, 17 and 23. The same token limit spans different durations at Qwen's 2 fps and Gemma's 1 fps.

| Section | Pages | Main question or writing task | Evidence to show once |
|---|---:|---|---|
| 1. Introduction | 1.00 | Why decide before knowing the question? | Timing diagram and audited QA headline |
| 2. Related Work | 0.50 | When does each prior rule update importance? | Arrival, accumulation, latest-context scoring and generation |
| 3. Framework Design | 1.25 | What freezes and what can still be evicted? | Score equation, lifecycle and model-specific layout |
| 4. Testing the Retention Mechanism | 1.75 | Does stopping help? Does waiting help? | One paired 9B study, age curves and concise voter and fade evidence |
| 5. Generalisation Across Video QA Models | 1.25 | Does the rule transfer across readers? | Whole-benchmark table and wrong-video control |
| 6. Scaling to Longer Streams | 1.00 | When does selection start to help, and does the gain persist? | Duration and cost figure, plus the matched capacity test if complete |
| 7. Streaming Video Generation | 0.50 | Can a returning subject be recovered? | Conditional H3 demonstration with Recent as the main comparison |
| 8. Conclusion | 0.25 | Which timing claims survived? | State the strongest supported finding and its limits |
| Editing and float allowance | 0.50 | Keep within eight pages | Reclaim §7 space if no matched demonstration finishes |

Keep one argument per results section. Appendix A holds timing diagnostics, B the layout and baseline controls, C the duration and cost details, and D the generation protocol. Keep scheduling, budgets and internal links out of the submitted paper.

## Evidence

Accuracy is in percent. Gains are percentage points over token-level Random, with 95% video bootstrap intervals. Compute differences from predictions before rounding.

| Model | Dataset | Recent | Random | Ours | Gain over Random | Full KV | Record |
|---|---|---:|---:|---:|---|---:|---|
| Qwen3.5-9B | LVBench | 38.2 | 48.7 | 56.6 | +7.8 [5.9, 9.9] | 59.6 | **Provisional** [ovo-161 code](../experiments/ovo_bench/m161.py), [ovo-03](../experiments/ovo_bench/reports/03_2026-10-28_lvbench_full_mainstream_main_table.md) |
| Qwen3.5-9B | Video-MME | 65.0 | 71.4 | 73.6 | +2.1 [1.1, 3.1] | 74.9 | [ovo-171 and correction](../experiments/ovo_bench/reports/171_2026-12-24_videomme_9b_main_rows.md), [ovo-181](../experiments/ovo_bench/reports/181_2026-12-25_videomme_9b_full_kv.md) |
| Gemma 4 E4B | LVBench | 28.7 | 34.3 | 42.5 | +8.2 [5.7, 10.7] | 40.4 | [ovo-179](../experiments/ovo_bench/reports/179_2026-12-24_gemma4_lvbench_main_rows.md) |
| Gemma 4 E4B | Video-MME | 50.6 | 54.1 | 56.6 | +2.5 [1.2, 3.8] | 55.7 | [ovo-180](../experiments/ovo_bench/reports/180_2026-12-24_gemma4_videomme_main_rows.md) |

LVBench has 103 videos and 1,549 questions. Video-MME has 900 videos and 2,700 questions without subtitles. The question arrives at video end. Both Qwen Full KV references came from separate jobs. The LVBench reference covers only 1,533 questions. Report that gap descriptively unless recomputed on matched IDs.

| Ready evidence | Interpretation and limit |
|---|---|
| [9B voters, ovo-173](../experiments/ovo_bench/reports/173_2026-12-25_salience_votes_9b.md) | The most salient quarter of voters scored 2.45 points below a random quarter [−4.14, −0.78]. This controls voter count. It does not establish that waiting beats arrival. |
| [2B timing, ovo-162](../experiments/ovo_bench/reports/162_2026-12-24_window_sweep_2b.md) and [fade, ovo-166](../experiments/ovo_bench/reports/166_2026-12-09_attention_course_first_impression.md) | Median fade window 6 s. Arrival minus 8 s was +0.45 [−1.03, +1.98]. The benefit of waiting is unresolved. The [answer-order diagnostic](../experiments/ovo_bench/reports/167_2026-12-10_first_option_check.md) motivates reporting four orders. |
| [Gemma controls, ovo-176](../experiments/ovo_bench/reports/176_2026-12-19_gemma4_design_parts.md) | Wrong-video memory cost 17.9 points in a separate run. Sharing selections cost 3.2 and copying Qwen's early-layer layout cost 13.0. The timing rule transfers more reliably than the layout. The corresponding 9B wrong-video drop of 24.8 awaits audit. |
| Duration groups, reports above | Qwen gains 0.0, 1.9 and 4.6 points on short, medium and long Video-MME. Gemma also gains 4.6 on long videos. Qwen LVBench estimates span 7.6–8.0 across duration groups. Different groups contain different questions. |
| [Cost, ovo-164](../experiments/ovo_bench/reports/164_2026-12-25_scoring_cost.md) | Across five videos of 30–140 minutes, 9B peak memory stayed at 19.6 GB while Full KV grew from 26.6 to 54.9 GB. Scoring and selection took 14.0 ms over 54.4 ms of encoding per one-second chunk. The 25.7% overhead used the fallback kernel. |

**DeltaS belongs in two distinct comparisons.** Our provisional 9B LVBench reproduction scores 47.6, with a paired gain of 8.9 [6.5, 11.4] for our method. Our 9B Video-MME result is missing. The [60.1 result](../experiments/ovo_bench/reports/160_2026-11-24_deltas_2b_videomme.md) is for 2B. Gemma lacks the required recurrent state. In Appendix B, pair the [published 8K results, Table 1](https://arxiv.org/pdf/2609.27470) with their own Full KV references (DeltaS / Full KV of 46.0 / 55.1 on LVBench and 69.7 / 74.5 on Video-MME). Do not subtract scores from different pipelines to claim a paired gain.

## Compute

All figures are **additional estimated GPU-hours**. These are aggregate compute costs, not elapsed time or reservations. Priorities below apply to the paper plan. Job numbers are planning labels, not new ledger IDs or run commands.

| Priority | Job | Section | Deliverable | GPU-hours |
|---|---|---|---|---:|
| P0 | 4a | 4 | Smoke checks, log volume and throughput | 1–2 |
| P0 | 4b | 4 | Arrival and frozen 1, 4 and 8 s windows with score logs | 30–40 |
| P0 | 4c | 4 | Running sum and newest-second rescoring, sharing 4b's reference | 15–20 |
| P0 | 7b, 7c | 4 | Age curves and disagreement analysis from Job 4 logs | 0 (CPU) |
| P0 | Audit | 4–6 | Verify ovo-161, reuse completed voter, fade, cost and QA runs | 0 (CPU) |
| P1 | 5 | 6 | Targeted short/medium Video-MME capacity test | 10–20 |
| P1 | 8 | 7 | H3 demonstration, including calibration and short references | 16–39 |
| P2 | DeltaS | 5 | Optional paired medium/long Video-MME subset only | 30–50 |

| Funding scope | Base hours | With 25% contingency, rounded up |
|---|---:|---:|
| P0 | 46–62 | 58–78 |
| **P0 + P1** | **72–121** | **90–152** |
| Including P2 | 102–171 | 128–214 |

The proposed **160-hour allocation excludes P2**. Confirm the complete plan under [AGENTS.md §§3–5](../AGENTS.md), including the thresholds for a single experiment above 20 GPU-hours or a plan above 50. Protect the 9B timing study and audit if queues slip. Prioritise Job 5 over the DeltaS subset. Defer the full LVBench budget sweep, model-size series, two-stage scoring, swaps and extra kernel profiling.

## Experiments

### Section 4 · One timing study, two questions

**Job 4 / ovo-182.** Use [the 2B sweep](../experiments/ovo_bench/m162.py) as a design reference and [the 9B pipeline](../experiments/ovo_bench/m161.py) as the baseline. The original [running record](../experiments/RUNNING.md) lists rank settling and a 16 s variant. The paper plan proposes 4 s and newest-second rescoring instead. Reconcile these before launch. Do not revive the deleted ovo-163 ticket.

| Contrast with the frozen 8 s reference | Question |
|---|---|
| Arrival chunk only | Does waiting help? |
| Running sum while retained | Does stopping help? |
| Newest second rescoring | Does current-scene relevance displace older information? |
| Next 1 s and next 4 s, each frozen | How sensitive is the decision to the length of the window? |

Hold the reader, protected recent region, allocation and 8K budget fixed across policies. One arrival chunk contains two sampled frames. The scoring pass normalises over cached keys, including the current chunk. The reference credits only later queries.

1. **Smoke.** Check three videos across the duration groups. Verify agreement with the reference, budget accounting, identical retention before any eviction, exclusion of own-chunk votes, and unchanged scores after freezing. Record storage and timing overhead. Resolve failed checks before full evaluation.
2. **Run.** Evaluate all 103 videos with the conditions for each video together. Shard by video. Use one 8 s reference across all contrasts.
3. **Log once.** In the same reference trajectory, save token ID, time, layer, head, own and later score, eligibility and final retention. Pool lag statistics over heads online. Keep detailed traces on a small subset. Preserve per-question predictions, answer order, seed, revision, model, kernel and cluster.
4. **Analyse on CPU.** Divide retained by eligible candidates per age bin, excluding protected entries. Within chunk, layer and head, compare high-own/low-later and low-own/high-later quartiles. Start with annotated evidence overlap. Use repetition or text overlap only if features or boxes are available. Check a small balanced sample blind to policy if feasible. These are proxies. The [2B evidence analysis](../experiments/ovo_bench/reports/178_2026-12-24_evidence_kept_question_use_crowding.md) already shows why coverage alone is insufficient.

| Observed outcome | What we can write |
|---|---|
| Frozen beats the updating policies | Name the policies it beats. Use the age curves to assess exposure and recency bias separately. |
| Later beats arrival | Subsequent context helps. Disagreement examples alone cannot prove distraction filtering. |
| Arrival contrast is uncertain | Report the interval. Do not claim equivalence without a justified margin and a prespecified test. |
| Arrival wins, or Job 4 is incomplete | Report the reversal or explicitly leave the 9B comparison open. Retain the cross-model results. |

**Shared QA analysis.** Use original-order accuracy and the four-order mean as a check. For new comparisons resample whole videos with every question and condition together, using 10,000 draws for 95% intervals. Use paired video randomisation tests with Holm correction for the three primary timing contrasts. Keep reported historical intervals with their original draw counts. Report incomplete coverage and negative results.

### Section 6 · When does the gain emerge?

**Job 5.** Use [m171.py](../experiments/ovo_bench/m171.py) as the reference. It already defines 2K and 4K variants. Verify the actual selected policies and add a reviewed 16K configuration in a new script.

- Time a stratified pilot. Before inspecting outcomes, fix the short/medium Video-MME video list from token counts, covering roughly 0.5–8 times historical capacity where feasible. Keep questions and inputs identical across budgets.
- Run frozen and Random at 2K, 4K, 8K and 16K. Reuse visual features, then maintain separate streaming forwards because different evictions affect subsequent attention. Validate the 8K result against ovo-171.
- For each storing layer, divide visual tokens that have left the protected window by **maximum older-token capacity** after reservations. Check the actual first eviction in that layer. Below capacity the zero gap is a sanity check.
- Plot accuracy, gain, intervals and video counts. For each crossing video compare the smallest fitting budget with the largest evicting budget. For videos with two or more evicting budgets, compare the first two in descending budget order. If unfinished, keep only the observed duration trend. Avoid a universal threshold claim.

### Section 7 · A conditional H3 demonstration

**Job 8.** The external [H3-StreamKV adaptation](https://github.com/cklxx/h3-stream-kv) updates historical scores with decay. It demonstrates bounded generation but does not test our frozen rule. Pin the revision before running. Keep the external evidence separate from new results.

Use MiniMax-H3 33B, 768 × 448, 16 denoising steps and 18 retained latent frames for bounded policies. Reserve 12 recent and six historical slots for the two-tier variants, counting anchors inside the budget. Match overlap, spatial grouping, prompt, seed and probes across the scoring comparison.

| Policy | Role |
|---|---|
| Recent | Primary practical baseline. Retain the newest frames up to capacity. |
| Random | Random historical frames plus the recent region. |
| Decayed updates | Existing 0.85 decay. Isolates the effect of freezing when compared with our rule. |
| First impression | Pool whole-frame votes across layers from the next chunk, then freeze. Verify invariance. |
| Full KV | Selected short fidelity references only. |

Use two separate six-chunk calibration prompts × four bounded policies. Time them before fixing a common 12–16 chunk length for the **40 main runs** (five continuous and five return prompts × four policies). Match seeds within pairs. Introduce the target after the pinned frame, keep it absent longer than the protected span, then request its return without repeating distinctive attributes.

Score attribute recovery blind to policy, count missing returns as failures and report every outcome. Record continuity, latency and peak VRAM. Use tail fidelity only for length-matched Full KV controls. A gain over decay without a gain over Recent supports no practical advantage over recency. Ten prompts support an exploratory demonstration only. If incomplete, omit the main-text generation claim.

## Handoff

Proposed responsibilities and internal milestones use Melbourne time (AEDT). Check the [task board](../tasks/README.md), [active work](../experiments/RUNNING.md) and [ledger](../experiments/ledger.csv) before claiming work.

| Target | Proposed lead | Completion checklist |
|---|---|---|
| 26 Dec | Bryan and Yue | Agree on claims, name, priorities and compute. Confirm authors, portal requirements and cluster availability. |
| 26–27 Dec | QA lead | Reconcile the 48 + 55 partitions, 103 unique videos and 1,549 question IDs. Check duplicates, answer orders, both cluster estimates and the paired DeltaS comparison. File ovo-161. |
| 27 Dec | Job 4 lead and independent reviewer | Confirm variants, ticket, code review, smoke criteria, logging cost and launch decision. Time Job 5 on spare capacity. |
| 28 Dec | Writing lead and H3 collaborator | Circulate a QA-only draft. Decide whether H3 can finish from calibration quality and throughput, independent of which policy wins. |
| 29–30 Dec | QA and analysis leads | Recover failed shards, produce timing and age plots, verify denominators and fix the scope. Stop adding conditions. |
| 31 Dec | Experiment leads | Finish runs by noon. Freeze evidence by 18:00. Archive configuration, job IDs, predictions, analysis commands, tables and uncertainty. |
| 1–3 Jan | Authors | Independently reproduce headline numbers, check limitations and anonymity, inspect the compiled PDF, submit by noon on 3 Jan and verify receipt. |

For new work, follow the [repository workflow](../AGENTS.md). GPU operators should use the [handoff runbook](../tasks/GPU_HANDOFF_2026-12-23.md) and [tracking issue](https://github.com/RenaGao/streaming_memory_training/issues/20). Keep raw outputs on the cluster. When a result changes, update its authoritative report and ledger first, then refresh the status, source link, compute estimate and date here.
