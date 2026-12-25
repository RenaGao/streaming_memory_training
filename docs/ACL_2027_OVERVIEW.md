# One Glance, a Thousand Frames: First-Impression Memory for Streaming Models

**ACL 2027 · Collaborator briefing · 26 December 2026 · `dev` at `a895be3`**

[Paper outline](#paper-outline) · [Compute](#compute) · [§4 Timing](#section-4-testing-the-retention-mechanism) · [§5 Video QA](#section-5-generalisation-across-video-qa-models) · [§6 Stream length](#section-6-scaling-to-longer-streams) · [§7 Generation](#section-7-streaming-video-generation) · [Handoff](#handoff)

## The paper in brief

At the end of a 64-minute LVBench video, a viewer asks what colour hair two children had. By then, a streaming assistant may have discarded the only frames that show the answer. It had to choose what to keep before it knew the question.

The paper asks **when a streaming model has enough context to judge what is worth remembering**. A decision on arrival misses what happens next. A running sum gives older tokens more opportunities to collect attention. Rescoring against the latest scene may discard details as soon as the scene changes.

We give each visual token a short observation window immediately **after** its arrival chunk. Subsequent queries contribute attention to the token's score. Once the window closes, the score freezes. A higher-scoring candidate can still displace that token hours later. This separates the time needed to estimate importance from the time a detail may remain useful.

**What we know.** On LVBench the estimated advantage over random retention is 7.8 percentage points for Qwen3.5-9B (audit pending) and 8.2 for Gemma 4 E4B. Both also improve on Random on Video-MME.

**What remains open.** These comparisons establish the value of selection. They cannot tell us whether waiting helps more than scoring immediately, or whether freezing is better than continuing to update. Job 4 isolates those decisions.

“One glance” means a brief period of observation, not a single frame. We call the proposed method **First-Impression Memory**. Search for **Later-Use Memory** or `base` in the code and reports. The proposed title and claims remain subject to Bryan and Yue's agreement.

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

The model processes each chunk once per policy with no weight updates. Its key–value (KV) cache holds the representations that later queries can attend to. The prefix and most recent 1,024 tokens stay protected. In the reference policy, only later queries vote. On exit, candidates compete with older entries by fixed score, separately per storing layer and KV head. QA uses an average budget of 8,192 entries per full-attention layer. Qwen3.5-9B uses layers 3, 7, 11 and 15 for older entries. Gemma 4 E4B splits storage equally among KV-owning layers 5, 11, 17 and 23. The same token limit spans different durations at Qwen's 2 fps and Gemma's 1 fps.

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

The results are grouped with the questions they answer below. **Paper sections and GPU job numbers are different.** Section 5 reports the cross-model evaluation. Job 5 varies the budget for Section 6.

| Paper section | What changes? | What stays fixed? | Status and primary output |
|---|---|---|---|
| 4 · Mechanism | Which queries count and when scoring ends | Qwen 9B, LVBench, 8K budget, storage layout | Voter result available. Job 4 timing table and retention curves pending. |
| 5 · Generalisation | Model family and benchmark | Timing rule and average 8K budget | Four QA evaluations available. Audit the 9B LVBench row before citing it as final. |
| 6 · Scaling | Duration, then capacity on the same videos | The scoring rule and, in each comparison, the reader | Duration and cost evidence available. Job 5 tests what happens when eviction starts. |
| 7 · Generation | The downstream use of memory | A short observation period followed by freezing | Only an external feasibility result exists. Job 8 would test our rule directly. |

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

### Section 4. Testing the Retention Mechanism

**Research question.** When should the model stop revising a token's score? Does waiting for subsequent context improve the decision in the first place?

**Hypothesis.** Later queries may help distinguish a persistent detail from a temporary distraction. Freezing may reduce the preference for old tokens under accumulation and the preference for recent tokens under rescoring. We need separate comparisons for these predictions.

**Evidence so far.** The voter experiment tests whose attention is useful. The window experiment tests how long to collect it.

- **[9B voters, ovo-173](../experiments/ovo_bench/reports/173_2026-12-25_salience_votes_9b.md).** The most salient quarter of voters scored 2.45 points below a random quarter [−4.14, −0.78]. This controls voter count. It does not establish that waiting beats arrival.
- **[2B timing, ovo-162](../experiments/ovo_bench/reports/162_2026-12-24_window_sweep_2b.md) and [fade, ovo-166](../experiments/ovo_bench/reports/166_2026-12-09_attention_course_first_impression.md).** Median fade window 6 s. Arrival minus 8 s was +0.45 [−1.03, +1.98]. The benefit of waiting is unresolved. The [answer-order diagnostic](../experiments/ovo_bench/reports/167_2026-12-10_first_option_check.md) motivates reporting four orders.

**Experiment and remaining work.** On all 103 LVBench videos, compare the following scoring policies under identical memory constraints.

**P0 · Job 4 / ovo-182.** Use [the 2B sweep](../experiments/ovo_bench/m162.py) as a design reference and [the 9B pipeline](../experiments/ovo_bench/m161.py) as the baseline. The original [running record](../experiments/RUNNING.md) lists rank settling and a 16 s variant. The paper plan proposes 4 s and newest-second rescoring instead. Reconcile these before launch. Do not revive the deleted ovo-163 ticket.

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

### Section 5. Generalisation Across Video QA Models

**Research question.** If the same timing rule is applied to a different model family, does it still retain information that helps answer questions about the video?

**Claim under evaluation.** The model can benefit from scoring each candidate during its first few seconds of context and then freezing that score. The choice of layers that store older information can depend on the architecture.

**Experiment.** Encode each video once per policy without revealing the question. Use the resulting cache for all of that video’s questions. Within each model and benchmark, compare policies on the same videos, questions and answer orders. For each comparison, subtract the baseline accuracy from our accuracy **within that model**. Comparing the resulting gains across families is more informative than comparing the models' raw scores.

| Comparison | What changes | What we learn |
|---|---|---|
| First-Impression vs Random | Replace attention with a fixed random priority for each candidate in the same layout. | Does the score select more useful entries than a random sample? |
| First-Impression vs Recent | Give the available slots to the newest entries. | Does retaining selected older details help beyond immediate context? |
| Own vs another video's memory | At question time replace the older store, preserving the question and recent context. | Is the model using information specific to the video? |
| First-Impression vs Full KV | Keep the entire history in the reference run. | How much accuracy is retained under a fixed memory budget? |
| Gemma layout ablation | Change which layers or heads share storage, holding the timing rule fixed. | Which implementation choices need to be adapted? |

**Results and provenance.** Accuracy is in percent. Gains are percentage points over token-level Random, with 95% video bootstrap intervals. Compute differences from predictions before rounding.

| Model | Dataset | Recent | Random | Ours | Gain over Random | Full KV | Record |
|---|---|---:|---:|---:|---|---:|---|
| Qwen3.5-9B | LVBench | 38.2 | 48.7 | 56.6 | +7.8 [5.9, 9.9] | 59.6 | **Provisional** [ovo-161 code](../experiments/ovo_bench/m161.py), [ovo-03](../experiments/ovo_bench/reports/03_2026-10-28_lvbench_full_mainstream_main_table.md) |
| Qwen3.5-9B | Video-MME | 65.0 | 71.4 | 73.6 | +2.1 [1.1, 3.1] | 74.9 | [ovo-171 and correction](../experiments/ovo_bench/reports/171_2026-12-24_videomme_9b_main_rows.md), [ovo-181](../experiments/ovo_bench/reports/181_2026-12-25_videomme_9b_full_kv.md) |
| Gemma 4 E4B | LVBench | 28.7 | 34.3 | 42.5 | +8.2 [5.7, 10.7] | 40.4 | [ovo-179](../experiments/ovo_bench/reports/179_2026-12-24_gemma4_lvbench_main_rows.md) |
| Gemma 4 E4B | Video-MME | 50.6 | 54.1 | 56.6 | +2.5 [1.2, 3.8] | 55.7 | [ovo-180](../experiments/ovo_bench/reports/180_2026-12-24_gemma4_videomme_main_rows.md) |

LVBench has 103 videos and 1,549 questions. Video-MME has 900 videos and 2,700 questions without subtitles. The question arrives at video end. Both Qwen Full KV references came from separate jobs. The LVBench reference covers only 1,533 questions. Report that gap descriptively unless recomputed on matched IDs.

**Findings.** The gain over Random is larger on LVBench than on Video-MME for both families. On Video-MME, Qwen comes within 1.3 points of Full KV. For Gemma the paired difference from Full KV is +0.8 points [−0.2, +1.9], which leaves the direction uncertain. Section 6 examines duration within each dataset before attributing the difference between benchmarks to memory pressure.

**[Gemma controls, ovo-176](../experiments/ovo_bench/reports/176_2026-12-19_gemma4_design_parts.md).** Wrong-video memory cost 17.9 points in a separate run. Sharing selections cost 3.2 and copying Qwen's early-layer layout cost 13.0. The frozen rule worked with Gemma’s own layout, while directly copying the Qwen allocation reduced accuracy. The corresponding 9B wrong-video drop of 24.8 awaits audit. The Gemma wrong-video comparison goes from 42.4% to 24.5% in the control run. Use that run's own baseline rather than the main table's 42.5%.

**Remaining work.** The full-dataset table needs an audit, not a new four-way benchmark run.

- [ ] **P0 · ovo-161.** Reconcile the two partitions (48 and 55 videos). Check that the union has 103 unique videos and 1,549 unique questions, with the same IDs across policies. Report each cluster's estimate, recompute the pooled paired intervals and attach the report and ledger entry to [T003](https://github.com/RenaGao/streaming_memory_training/issues/5).
- [ ] **P0 · before writing.** Verify the wrong-video and DeltaS contrasts from the paired predictions. Preserve the Full KV coverage footnote and the original-order and four-order results. Update the abstract and introduction only after the audit.
- [ ] **P2 · optional.** If separately approved, run the 9B DeltaS comparison on the medium and long Video-MME subsets. Label it as a subset in the appendix. Leave the full-dataset cell unreported.

**How to report DeltaS.** Our provisional 9B LVBench reproduction scores 47.6, with a paired gain of 8.9 [6.5, 11.4] for our method. Our 9B Video-MME result is missing. The [60.1 result](../experiments/ovo_bench/reports/160_2026-11-24_deltas_2b_videomme.md) is for 2B. Gemma lacks the required recurrent state. In Appendix B, pair the [published 8K results, Table 1](https://arxiv.org/pdf/2609.27470) with their own Full KV references (DeltaS / Full KV of 46.0 / 55.1 on LVBench and 69.7 / 74.5 on Video-MME). Do not subtract scores from different pipelines to claim a paired gain.

### Section 6. Scaling to Longer Streams

**Research question.** How does the advantage change as more of the stream must be discarded, and how much memory and time does selection require?

**Hypothesis.** When every eligible token fits, the choice of ranking rule cannot change the retained set. Once tokens compete for slots, the score may help preserve useful details. The advantage may level off under heavy compression even as absolute accuracy falls.

**Evidence so far.** Regroup the predictions in Section 5 by duration. This analysis requires no extra inference and is not an independent replication.

- **Duration groups.** Qwen gains 0.0, 1.9 and 4.6 points on short, medium and long Video-MME. Gemma also gains 4.6 on long videos. Qwen LVBench estimates span 7.6–8.0 across duration groups. Different groups contain different questions.
- **[Cost, ovo-164](../experiments/ovo_bench/reports/164_2026-12-25_scoring_cost.md).** Across five videos of 30–140 minutes, 9B peak memory stayed at 19.6 GB while Full KV grew from 26.6 to 54.9 GB. Scoring and selection took 14.0 ms over 54.4 ms of encoding per one-second chunk. The 25.7% overhead used the fallback kernel.

**Experiment and remaining work.** A longer video may also contain harder questions. Varying capacity on the same video lets us separate the effect of evicting more tokens from differences between videos.

**P1 · Job 5 (10–20 GPU-hours, pending calibration).** Use [m171.py](../experiments/ovo_bench/m171.py) as the reference. It already defines 2K and 4K variants. Verify the actual selected policies and add a reviewed 16K configuration in a new script.

- Time a stratified pilot. Before inspecting outcomes, fix the short/medium Video-MME video list from token counts, covering roughly 0.5–8 times historical capacity where feasible. Keep questions and inputs identical across budgets.
- Run frozen and Random at 2K, 4K, 8K and 16K. Reuse visual features, then maintain separate streaming forwards because different evictions affect subsequent attention. Validate the 8K result against ovo-171.
- For each storing layer, divide visual tokens that have left the protected window by **maximum older-token capacity** after reservations. Check the actual first eviction in that layer. Below capacity the zero gap is a sanity check.
- Plot accuracy, gain, intervals and video counts. For each crossing video compare the smallest fitting budget with the largest evicting budget. For videos with two or more evicting budgets, compare the first two in descending budget order. If unfinished, keep only the observed duration trend. Avoid a universal threshold claim.

### Section 7. Streaming Video Generation

**Research question.** Can a generator use the immediate context of a completed chunk to preserve details that must reappear after a long absence?

**Hypothesis.** Selective retention should be most useful when a subject returns after leaving the protected window. Recent frames may already be sufficient for continuous action. A paired continuation provides a control for that possibility.

**Evidence so far.** In the external six-chunk comparison, Recent was closer to Full KV on latent cosine and PSNR, while shared-frame selection led on SSIM. The metrics disagree, and none measures whether a returning subject retains its earlier appearance.

**Experiment and remaining work.** Change the unit of retention from tokens to complete latent frames. Test the timing principle by varying whether subsequent chunks can keep revising each historical frame's score.

**P1 · Job 8 (16–39 GPU-hours, pending calibration).** The external [H3-StreamKV adaptation](https://github.com/cklxx/h3-stream-kv) updates historical scores with decay. It demonstrates bounded generation but does not test our frozen rule. Pin the revision before running. Keep the external evidence separate from new results.

Use MiniMax-H3 33B, 768 × 448, 16 denoising steps and 18 retained latent frames for bounded policies. Reserve 12 recent and six historical slots for the two-tier variants, counting anchors inside the budget. Match overlap, spatial grouping, prompt, seed and probes across the scoring comparison.

| Policy | Role |
|---|---|
| Recent | Primary practical baseline. Retain the newest frames up to capacity. |
| Random | Random historical frames plus the recent region. |
| Decayed updates | Existing 0.85 decay. Isolates the effect of freezing when compared with our rule. |
| First impression | Pool whole-frame votes across layers from the next chunk, then freeze. Verify invariance. |
| Full KV | Selected short fidelity references only. |

Use two separate six-chunk calibration prompts × four bounded policies. Time them before fixing a common 12–16 chunk length for the **40 main runs** (five continuous and five return prompts × four policies). Match seeds within pairs. Introduce the target after the pinned frame, keep it absent longer than the protected span, then request its return without repeating distinctive attributes.

Score attribute recovery blind to policy, count missing returns as failures and report every outcome. Record continuity, latency and peak VRAM. Use tail fidelity only for length-matched Full KV controls. Ten prompts support an exploratory demonstration only.

**Writing decision.** If frozen scores outperform Recent and decayed updates on the return pairs, describe the observed improvement on those prompts. If they beat decay alone, the result concerns the update rule. If Recent matches or wins, report that boundary. Without the matched experiment, cite the external demonstration in the appendix and remove any claim that our timing rule improved generation.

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
