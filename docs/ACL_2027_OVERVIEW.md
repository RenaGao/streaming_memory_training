# One Glance, a Thousand Frames: First-Impression Memory for Streaming Models

**ACL 2027 · Collaborator briefing · 26 December 2026 · Evidence snapshot from `dev` at `a895be3`**

[Decisions](#decisions-before-launch) · [Core idea](#core-idea) · [Method](#method-and-cache-settings) · [Page plan](#eight-page-plan) · [Section status](#section-status-and-job-numbers) · [GPU budget](#gpu-budget-and-priorities) · [Timeline](#submission-timeline-and-proposed-owners)

[§4 Timing](#section-4-timing) · [§5 Cross-model video QA](#section-5-cross-model-video-qa) · [§6 Long streams](#section-6-remembering-over-long-streams) · [§7 Applications](#section-7-applications-of-long-term-visual-memory) · [Screen protocol](#job-9-synthetic-screen-memory) · [H3 protocol](#job-8-streaming-video-generation)

## Decisions before launch

> **First, audit the Qwen3.5-9B LVBench result and agree on the Job 4 comparison.** The [GPU runbook, §5a](../tasks/GPU_HANDOFF_2026-12-23.md) still marks Job 4 **not ready**. This overview does not authorise a launch.

| Decision or deliverable | Current state | Next action |
|---|---|---|
| 9B main result, [T003 / #5](https://github.com/RenaGao/streaming_memory_training/issues/5) | Two partitions reported in the paper plan. No final ovo-161 ledger row | Reconcile IDs and predictions, then publish the report and ledger entry |
| Job 4, ovo-182, [handoff #20](https://github.com/RenaGao/streaming_memory_training/issues/20) | Planned. The runbook and proposed variants differ | Agree on the list, update the ticket and runbook, review the code and pass the smoke checks |
| Collaborator GPUs | **145 GPU-hours requested in the plan** for P0 and P1. Approval and throughput unconfirmed | Confirm the whole allocation, hardware, wall-time limits and workers before scheduling |
| §7 applications | Both studies are planned. Neither has run under this protocol. | Prepare both pilots for 28 Dec. Decide what fits on 30 Dec. |
| Manuscript | Sections 1–3 and completed QA results can be drafted now | Freeze evidence on **31 Dec**, aim to submit **3 Jan** ahead of the [4 Jan ARR deadline](https://aclrollingreview.org/dates) |

<a name="the-paper-in-brief"></a>

## Core idea

**Can a few seconds of observation tell a model what to remember half an hour later?** A desktop assistant might need an invoice total long after the user has closed the document. [OpenAI Skydive](https://openai.com/index/meet-skydive/) motivates this continuous observation setting. The independent [ummInfer runtime](https://github.com/thinkseek/ummInfer) offers examples of scripted desktop tasks. We make no claims about Skydive’s internal memory.

A long recording can end with a question about its final second. The paper therefore measures both **stream duration** and **the delay since the last annotated evidence**.

At the end of a 64-minute LVBench video, a viewer asks what colour hair two children had. When they first appeared, the model had no way of knowing what the viewer would ask. A decision on arrival misses what happens next. A running sum gives older tokens more opportunities to collect attention. Rescoring against the latest scene may discard details as soon as the scene changes.

We give each visual token a short observation window immediately **after** its arrival chunk. Subsequent queries contribute attention to the token's score. Once the window closes, the score freezes. A higher-scoring candidate can still displace that token hours later. This separates the time needed to estimate importance from the time a detail may remain useful.

**What we know.** On LVBench the estimated advantage over random retention is 7.8 percentage points for Qwen3.5-9B (audit pending) and 8.2 for Gemma 4 E4B. Both also improve on Random on Video-MME.

**What remains open.** These comparisons establish the value of selection. They cannot tell us whether waiting helps more than scoring immediately, or whether freezing is better than continuing to update. Job 4 isolates those decisions. Section 6 tests how far back the model can use evidence. Section 7 considers controlled screen recall and subject reappearance in generated video.

“One glance” refers to a brief observation period. Bryan and Yue still need to agree on the working title and claims.

## Method and cache settings

The central comparison changes **which observations count** for one surviving token. Here each column is a chunk. The three-chunk window is illustrative.

```text
                          arrival                 current scene
                             t   +1  +2  +3  +4  +5  +6  +7
Arrival only                 X    .   .   .   .   .   .   .
First-impression window      .    X   X   X   .   .   .   .   score freezes after +3
Running sum                  .    X   X   X   X   X   X   X
Newest chunk rescores        .    .   .   .   .   .   .   X   moves with the stream
```

Each policy processes the stream once with frozen model weights. The key–value (KV) cache stores the information available to later queries.

| Setting | Video QA protocol |
|---|---|
| Protected entries | Keep the prefix and the most recent 1,024 tokens. |
| Scoring | Sum attention from subsequent chunks during the observation window. Exclude votes from the arrival chunk. |
| Eviction | Freeze the score when the window closes. Rank candidates separately for each storage layer and KV head. A frozen score does not guarantee a permanent slot. |
| Capacity | Average of 8,192 entries per full-attention layer. |
| Qwen3.5-9B | Sample at 2 frames per second. Store older entries in layers 3, 7, 11 and 15. |
| Gemma 4 E4B | Sample at 1 frame per second. Divide older storage equally among KV-owning layers 5, 11, 17 and 23. |

Equal token budgets can cover different amounts of video. Check the number of visual tokens per second for each model before converting a window to seconds.

<a name="paper-outline"></a>

## Eight-page plan

| Section | Pages | Main question or writing task | Evidence to show once |
|---|---:|---|---|
| 1. Introduction | 1.00 | Why decide before knowing the question? | Timing diagram and audited QA headline |
| 2. Related Work | 0.50 | When does each prior rule update importance? | Arrival, accumulation, latest-context scoring and generation |
| 3. Framework Design | 1.25 | What freezes and what can still be evicted? | Score equation, lifecycle and model-specific layout |
| 4. Testing the Retention Mechanism | 1.50 | Does stopping help? Does waiting help? | One paired 9B study, age curves and concise voter and fade evidence |
| 5. Generalisation Across Video QA Models | 1.25 | Does the rule transfer across readers? | Whole-benchmark table and wrong-video control |
| 6. Remembering Over Long Streams | 1.25 | How old is the evidence the model can use? | Delay, stream duration and cost figure |
| 7. Applications of Long-Term Visual Memory | 0.75 | Does the method help after a detail disappears? | Screen recall and/or H3 reappearance, placement open |
| 8. Conclusion | 0.25 | Which timing claims survived? | State the strongest supported finding and its limits |
| Editing and float allowance | 0.25 | Keep within eight pages | Reclaim §7 space if no matched demonstration finishes |

Keep one argument per results section. Appendix A holds timing diagnostics, B the layout and baseline controls, C the delay and cost details, D the screen protocol and E the H3 protocol. Keep scheduling, budgets and internal links out of the submitted paper.

<a name="evidence"></a>

## Section status and job numbers

- **§** identifies a manuscript section. **Job** identifies planned work. Job 5 tests capacity for §6.
- **ovo-** identifies an experiment in the repository. **T** and **#** refer to a task and its GitHub issue.
- **First-Impression Memory** is the proposed name. Search for **Later-Use Memory** or `base` in code and reports.

| Paper section | What changes | Priority and work | Current status |
|---|---|---|---|
| [§4 Timing](#section-4-timing) | Which queries vote and when scoring stops | P0 · Job 4 (ovo-182) | Voter results available. Agree on timing variants before launch. |
| [§5 Cross-model video QA](#section-5-cross-model-video-qa) | Model family and benchmark | P0 · Audit ovo-161 | Four evaluations available. Check the Qwen LVBench partitions on CPU. |
| [§6 Long streams](#section-6-remembering-over-long-streams) | Duration, evidence delay and measured costs | P0 · CPU analysis | Join LVBench timestamps and predictions. Job 5 is optional. |
| [§7 Screen memory](#job-9-synthetic-screen-memory) | Delay after removal | P1 · Job 9 | Pilot pending. Automatic evaluation. |
| [§7 Generation](#job-8-streaming-video-generation) | Subject absence | P1 · Job 8 | Pilot pending. Arrange blinded scoring. |

<a name="compute"></a>

## GPU budget and priorities

**Request 145 GPU-hours for P0 and both P1 studies, pending approval.** The upper estimate of 114 hours becomes 142.5 with a 25% reserve. Protect Job 4. Confirm hardware, independent reviews, tickets and smoke checks before launch.

The estimates cover additional GPU time summed across workers. Elapsed time depends on hardware and queue availability.

| Funding scope | Base hours | With 25% contingency, rounded up |
|---|---:|---:|
| P0 | 46–62 | 58–78 |
| P1 only, both applications | 22–52 | 28–65 |
| **P0 + P1** | **68–114** | **85–143** |
| Including P2 | 108–184 | 135–230 |

| Priority | Job | Section | Deliverable | GPU-hours |
|---|---|---|---|---:|
| P0 | 4a | 4 | Smoke checks, log volume and throughput | 1–2 |
| P0 | 4b | 4 | Arrival and frozen 1, 4 and 8 s windows with score logs | 30–40 |
| P0 | 4c | 4 | Running sum and newest-second rescoring, sharing 4b's reference | 15–20 |
| P0 | 7b, 7c | 4 | Age curves and disagreement analysis from Job 4 logs | 0 (CPU) |
| P0 | Audit | 4–6 | Verify ovo-161, reuse completed voter, fade, cost and QA runs | 0 (CPU) |
| P0 | Delay | 6 | Join existing predictions and evidence timestamps if available | 0 (CPU) |
| P1 | 9a | 7 | Screen readability and timing pilot | 1–3 |
| P1 | 9b | 7 | Full screen evaluation with automatic scoring | 5–10 |
| P1 | 8 | 7 | H3 demonstration, including calibration and short references | 16–39 |
| P2 | 5 | 6 | Targeted short/medium Video-MME capacity test | 10–20 |
| P2 | DeltaS | 5 | Optional paired medium/long Video-MME subset only | 30–50 |

Confirm the complete plan under [AGENTS.md §§3–5](../AGENTS.md), including the thresholds for a single experiment above 20 GPU-hours or a plan above 50. Protect the 9B timing study and audit if queues slip. Prioritise Job 5 over the DeltaS subset. Defer the full LVBench budget sweep, model-size series, two-stage scoring, swaps and extra kernel profiling.

<a name="experiments"></a>

## Experiment plans and writing decisions

> **QA analysis for §§4–6.** Report original-order accuracy as the primary result. Use the four-order mean as a check. For new comparisons resample whole videos with every question and condition together, using 10,000 draws for 95% intervals. For §4 only, use paired video randomisation tests with Holm correction for the three primary timing contrasts. Keep reported historical intervals with their original draw counts. Report incomplete coverage and negative results.

<a name="section-4-testing-the-retention-mechanism"></a>

### Section 4. Timing

**P0 · Job 4 (ovo-182) · Awaiting agreement on variants**

#### Question and current evidence

When should the model stop revising a token's score? Does waiting for subsequent context improve the decision in the first place?

Later queries may help distinguish a persistent detail from a temporary distraction. Freezing may reduce the preference for old tokens under accumulation and the preference for recent tokens under rescoring. We need separate comparisons for these predictions.

**Evidence so far.** The voter experiment tests whose attention is useful. The window experiment tests how long to collect it.

- **[9B voters, ovo-173](../experiments/ovo_bench/reports/173_2026-12-25_salience_votes_9b.md).** The most salient quarter of voters scored 2.45 points below a random quarter [−4.14, −0.78]. This controls voter count. It does not establish that waiting beats arrival.
- **[2B timing, ovo-162](../experiments/ovo_bench/reports/162_2026-12-24_window_sweep_2b.md) and [fade, ovo-166](../experiments/ovo_bench/reports/166_2026-12-09_attention_course_first_impression.md).** Median fade window 6 s. Arrival minus 8 s was +0.45 [−1.03, +1.98]. The benefit of waiting is unresolved. The [answer-order diagnostic](../experiments/ovo_bench/reports/167_2026-12-10_first_option_check.md) motivates reporting four orders.

#### Remaining work

On all 103 LVBench videos, compare the following scoring policies under identical memory constraints.

| Contrast with the frozen 8 s reference | Question |
|---|---|
| Arrival chunk only | Does waiting help? |
| Running sum while retained | Does stopping help? |
| Newest second rescoring | Does current-scene relevance displace older information? |
| Next 1 s and next 4 s, each frozen | How sensitive is the decision to the length of the window? |

Hold the reader, protected recent region, allocation and 8K budget fixed across policies. One arrival chunk contains two sampled frames. The scoring pass normalises over cached keys, including the current chunk. The reference credits only later queries.

- [ ] Resolve the variant list with the GPU lead. The [running record](../experiments/RUNNING.md) lists rank settling and a 16 s window. The paper plan proposes a 4 s window and newest-second rescoring instead.
- [ ] Update the ticket and runbook, review the implementation and pass the smoke checks before the full run.

<details>
<summary>Job 4 implementation, logging and CPU analysis</summary>

Use [the 2B sweep](../experiments/ovo_bench/m162.py) as a design reference and [the 9B pipeline](../experiments/ovo_bench/m161.py) as the baseline. Do not revive the deleted ovo-163 ticket.

- [ ] **Smoke.** Check three videos across the duration groups. Verify agreement with the reference, budget accounting, identical retention before any eviction, exclusion of own-chunk votes, and unchanged scores after freezing. Record storage and timing overhead. Resolve failed checks before full evaluation.
- [ ] **Run.** Evaluate all 103 videos with the conditions for each video together. Shard by video. Use one 8 s reference across all contrasts.
- [ ] **Log once.** In the same reference trajectory, save token ID, time, layer, head, own and later score, eligibility and final retention. Pool lag statistics over heads online. Keep detailed traces on a small subset. Preserve per-question predictions, answer order, seed, revision, model, kernel and cluster.
- [ ] **Analyse on CPU.** Divide retained by eligible candidates per age bin, excluding protected entries. Within chunk, layer and head, compare high-own/low-later and low-own/high-later quartiles. Start with annotated evidence overlap. Use repetition or text overlap only if features or boxes are available. Check a small balanced sample blind to policy if feasible. These are proxies. The [2B evidence analysis](../experiments/ovo_bench/reports/178_2026-12-24_evidence_kept_question_use_crowding.md) already shows why coverage alone is insufficient.

</details>

#### What the paper can claim

| Observed outcome | What we can write |
|---|---|
| Frozen beats the updating policies | Name the policies it beats. Use the age curves to assess exposure and recency bias separately. |
| Later beats arrival | Subsequent context helps. Disagreement examples alone cannot prove distraction filtering. |
| Arrival contrast is uncertain | Report the interval. Do not claim equivalence without a justified margin and a prespecified test. |
| Arrival wins, or Job 4 is incomplete | Report the reversal or explicitly leave the 9B comparison open. Retain the cross-model results. |

<a name="section-5-generalisation-across-video-qa-models"></a>

### Section 5. Cross-model video QA

**P0 · Audit ovo-161 · No new full-benchmark run required**

#### Question and current evidence

If the same timing rule is applied to a different model family, does it still retain information that helps answer questions about the video?

The model can benefit from scoring each candidate during its first few seconds of context and then freezing that score. The choice of layers that store older information can depend on the architecture.

**Experiment.** Encode each video once per policy without revealing the question. Use the resulting cache for all of that video’s questions. Within each model and benchmark, compare policies on the same videos, questions and answer orders. For each comparison, subtract the baseline accuracy from our accuracy **within that model**. Comparing the resulting gains across families is more informative than comparing the models' raw scores.

**Results and provenance.** Accuracy is in percent. Gains are percentage points over token-level Random, with 95% video bootstrap intervals. Compute differences from predictions before rounding.

| Model | Dataset | Recent | Random | Ours | Gain over Random | Full KV | Status |
|---|---|---:|---:|---:|---|---:| --- |
| Qwen3.5-9B | LVBench | 38.2 | 48.7 | 56.6 | +7.8 [5.9, 9.9] | 59.6 | **Audit needed** |
| Qwen3.5-9B | Video-MME | 65.0 | 71.4 | 73.6 | +2.1 [1.1, 3.1] | 74.9 | Reported |
| Gemma 4 E4B | LVBench | 28.7 | 34.3 | 42.5 | +8.2 [5.7, 10.7] | 40.4 | Reported |
| Gemma 4 E4B | Video-MME | 50.6 | 54.1 | 56.6 | +2.5 [1.2, 3.8] | 55.7 | Reported |

LVBench has 103 videos and 1,549 questions. Video-MME has 900 videos and 2,700 questions without subtitles. The question arrives at video end. Both Qwen Full KV references came from separate jobs. The LVBench reference covers only 1,533 questions. Report that gap descriptively unless recomputed on matched IDs.

**Findings.** The gain over Random is larger on LVBench than on Video-MME for both families. On Video-MME, Qwen comes within 1.3 points of Full KV. For Gemma the paired difference from Full KV is +0.8 points [−0.2, +1.9], which leaves the direction uncertain. Section 6 examines duration within each dataset before attributing the difference between benchmarks to memory pressure.

<details>
<summary>QA comparison design and source records</summary>

| Comparison | What changes | What we learn |
|---|---|---|
| First-Impression vs Random | Replace attention with a fixed random priority for each candidate in the same layout. | Does the score select more useful entries than a random sample? |
| First-Impression vs Recent | Give the available slots to the newest entries. | Does retaining selected older details help beyond immediate context? |
| Own vs another video's memory | At question time replace the older store, preserving the question and recent context. | Is the model using information specific to the video? |
| First-Impression vs Full KV | Keep the entire history in the reference run. | How much accuracy is retained under a fixed memory budget? |
| Gemma layout ablation | Change which layers or heads share storage, holding the timing rule fixed. | Which implementation choices need to be adapted? |

- **Qwen3.5-9B · LVBench** [ovo-161 code](../experiments/ovo_bench/m161.py), [ovo-03](../experiments/ovo_bench/reports/03_2026-10-28_lvbench_full_mainstream_main_table.md)
- **Qwen3.5-9B · Video-MME** [ovo-171 and correction](../experiments/ovo_bench/reports/171_2026-12-24_videomme_9b_main_rows.md), [ovo-181](../experiments/ovo_bench/reports/181_2026-12-25_videomme_9b_full_kv.md)
- **Gemma 4 E4B · LVBench** [ovo-179](../experiments/ovo_bench/reports/179_2026-12-24_gemma4_lvbench_main_rows.md)
- **Gemma 4 E4B · Video-MME** [ovo-180](../experiments/ovo_bench/reports/180_2026-12-24_gemma4_videomme_main_rows.md)

</details>

**[Gemma controls, ovo-176](../experiments/ovo_bench/reports/176_2026-12-19_gemma4_design_parts.md).** Wrong-video memory cost 17.9 points in a separate run. Sharing selections cost 3.2 and copying Qwen's early-layer layout cost 13.0. The frozen rule worked with Gemma’s own layout, while directly copying the Qwen allocation reduced accuracy. The corresponding 9B wrong-video drop of 24.8 awaits audit. The Gemma wrong-video comparison goes from 42.4% to 24.5% in the control run. Use that run's own baseline rather than the main table's 42.5%.

#### Remaining work

- [ ] **P0 · ovo-161.** Reconcile the two partitions (48 and 55 videos). Check that the union has 103 unique videos and 1,549 unique questions, with the same IDs across policies. Report each cluster's estimate, recompute the pooled paired intervals and attach the report and ledger entry to [T003](https://github.com/RenaGao/streaming_memory_training/issues/5).
- [ ] **P0 · before writing.** Verify the wrong-video and DeltaS contrasts from the paired predictions. Preserve the Full KV coverage footnote and the original-order and four-order results. Update the abstract and introduction only after the audit.
- [ ] **P2 · optional.** If separately approved, run the 9B DeltaS comparison on the medium and long Video-MME subsets. Label it as a subset in the appendix. Leave the full-dataset cell unreported.

#### What the paper can claim

Both model families score higher with First-Impression Memory than with Random on both benchmarks. Keep the Qwen LVBench estimate provisional until the audit closes. The Gemma controls show why the storage layout must be specified for each architecture.

| DeltaS comparison | Reporting rule |
|---|---|
| Qwen 9B on LVBench | Provisional in-house DeltaS accuracy is 47.6%. Our paired gain is +8.9 points [6.5, 11.4], pending audit. |
| Qwen 9B on Video-MME | Leave the in-house result blank. The [60.1 result](../experiments/ovo_bench/reports/160_2026-11-24_deltas_2b_videomme.md) is for 2B. |
| Gemma | DeltaS requires recurrent state that Gemma lacks. |
| Published results | In Appendix B, show [Table 1 at 8K](https://arxiv.org/pdf/2609.27470) alongside its own Full KV references. DeltaS / Full KV scores are 46.0 / 55.1 on LVBench and 69.7 / 74.5 on Video-MME. Keep comparisons within each pipeline. |

<a name="section-6-scaling-to-longer-streams"></a>

<a name="section-6-stream-length-and-capacity"></a>

### Section 6. Remembering over long streams

**P0 · Evidence delay on LVBench · CPU analysis pending**

#### Question and current evidence

How far back can the model use evidence, and what does that cost as the stream grows?

When every eligible token fits, the choice of ranking rule cannot change the retained set. Once tokens compete for slots, the score may help preserve useful details. The advantage may level off under heavy compression even as absolute accuracy falls.

Regroup the predictions in Section 5 by duration. This analysis requires no extra inference and is not an independent replication.

- **Duration groups.** Qwen gains 0.0, 1.9 and 4.6 points on short, medium and long Video-MME. Gemma also gains 4.6 on long videos. Qwen LVBench estimates span 7.6–8.0 across duration groups. Different groups contain different questions.
- **[Cost, ovo-164](../experiments/ovo_bench/reports/164_2026-12-25_scoring_cost.md).** Across five videos of 30–140 minutes, 9B peak memory stayed at 19.6 GB while Full KV grew from 26.6 to 54.9 GB. Scoring and selection took 14.0 ms over 54.4 ms of encoding per one-second chunk. The 25.7% overhead used the fallback kernel.

#### Remaining work

**Measure the delay.** Join the audited Qwen3.5-9B LVBench predictions to annotations by video and question ID. Subtract the end of the last annotated evidence span from the question time at video end. Count missing or invalid timestamps separately. Repeat on single-span questions because the latest span can understate how long earlier information was needed.

**Report uncertainty.** Start bins at 0, 1, 5, 15, 30 and 60 minutes. Merge sparse neighbours using counts alone before viewing accuracy. Report questions, videos, accuracy and paired gains over Recent and Random with 10,000 video bootstrap draws and 95% intervals. Compare within duration groups where possible. The delay is an observational proxy. A detail may recur outside the annotations.

**Check the inputs.** This costs zero extra GPU-hours if the paired outputs and timestamps are available. If they cannot be matched, report coverage and withhold the unsupported delay claim. Do not infer long recall from total video length.

- [ ] Audit the timestamp join and freeze the bins.
- [ ] Plot paired gains by delay alongside the existing duration and cost results.

<details>
<summary>Job 5 sampling, capacity calculation and paired analysis</summary>

**P2 · Job 5 (10–20 GPU-hours, pending calibration).** Use [m171.py](../experiments/ovo_bench/m171.py) as the reference. It already defines 2K and 4K variants. Verify the actual selected policies and add a reviewed 16K configuration in a new script.

- [ ] Time a stratified pilot. Before inspecting outcomes, fix the short/medium Video-MME video list from token counts, covering roughly 0.5–8 times historical capacity where feasible. Keep questions and inputs identical across budgets.
- [ ] Run frozen and Random at 2K, 4K, 8K and 16K. Reuse visual features, then maintain separate streaming forwards because different evictions affect subsequent attention. Validate the 8K result against ovo-171.
- [ ] For each storing layer, divide visual tokens that have left the protected window by **maximum older-token capacity** after reservations. Check the actual first eviction in that layer. Below capacity the zero gap is a sanity check.
- [ ] Plot accuracy, gain, intervals and video counts. For each crossing video compare the smallest fitting budget with the largest evicting budget. For videos with two or more evicting budgets, compare the first two in descending budget order.

</details>

#### What the paper can claim

The observed gain grows across Video-MME duration groups and stays near eight points across LVBench groups for Qwen. Report delay results separately with uncertainty. Limit memory and runtime claims to the five profiled videos and measured kernel.

<a name="section-7-streaming-video-generation"></a>

<a name="section-7-video-generation"></a>

### Section 7. Applications of long-term visual memory

**P1 · Both pilots planned for 28 Dec · Manuscript placement open**

#### Question and current evidence

Can an early observation support later recall or visual continuity once a detail disappears? Screen QA tests access to specific facts. H3 tests whether generated subjects retain their appearance. Recent is the practical baseline in both. Keep their metrics separate.

Neither experiment has results for our frozen rule. [H3-StreamKV](https://github.com/cklxx/h3-stream-kv) reports bounded generation with whole-frame retention. Pin its revision and verify how it updates scores before adapting it.

#### Remaining work

- [ ] Prepare separate tickets, scripts and independent reviews. Confirm available GPUs and a blinded H3 scorer.
- [ ] Pilot both studies. Reforecast each independently and record any failed checks before full evaluation.

#### Job 9. Synthetic screen memory

**6–13 GPU-hours including the pilot.** Use recorded pixels from scripted browser sessions. No participant recruitment, manual recording or manual grading.

```text
Five facts disappear      Scripted activity continues for 30 minutes
         0 ──── 1 min ──── 5 min ───────── 15 min ───────── 30 min
                  ↓          ↓                ↓                ↓
               5 probes   5 probes         5 probes         5 probes
Each probe reads a copy of the state. No answer enters the stream.
```

**Generate the sessions.** Use a seeded browser script to render 30 independent desktop sessions with fictional invoices, calendars, messages and documents. Capture at 2 fps with the same visual token limit as the 9B QA runs. Save frame times, random seeds, layouts, event IDs, values, evidence intervals and answer keys. No human recording or annotation is required.

**Control the evidence.** Show five target facts in the opening sequence. For example, ask later for the total on a named invoice. Show a matched decoy alongside each target. Randomise positions and counterbalance whether the cursor highlights the target or the decoy. Keep both visible for equal time. Use a common final display, then remove all five facts together.

**Vary interference.** Follow the display with 30 minutes of scripted activity. Assign 15 sessions to unrelated tasks and 15 to similar documents with different identifiers and values. Prevent reappearance of the answers or cues in later frames, filenames and prompts. Treat the interaction and interference comparisons as exploratory.

**Ask without changing history.** At 1, 5, 15 and 30 minutes after removal, ask five four-choice questions about the same facts using plausible, type-matched distractors. Balance correct positions across the set. Fork each question from the unmodified cache and recurrent state, discard the answer branch and verify that the next stream state matches a run without questions.

**Match the policies.** Run Qwen3.5-9B once per session per policy. Compare Recent, fixed Random, arrival-only and frozen 8 s scores at 8K, plus Full KV as an unbounded reference. Keep the input, question order and sampling fixed. Share vision features where possible. Keep separate streaming states.

**Pilot before scaling.** Use separate seeds for a short readability check and a full-length rehearsal. Verify immediate Full KV accuracy against a proposed 90% minimum on 20 held-out questions, test a blank-screen control for answer leakage, check eviction and branch isolation, and measure peak memory, token rate and elapsed time per policy. Fix rendering problems before locking the protocol. Report any missing Full KV coverage.

**Score automatically.** Match the predicted option to the answer key. Count invalid responses as errors. The primary comparison is frozen minus Recent at 30 minutes. Report Random, arrival and Full KV separately and plot accuracy at all delays. Bootstrap whole sessions in pairs across policies with 10,000 draws for 95% intervals. The 600 probes per policy cover 150 distinct facts in 30 independent sessions.

<details>
<summary>Job 9 throughput assumptions and GPU breakdown</summary>

The [A100 cost profile](../experiments/ovo_bench/reports/164_2026-12-25_scoring_cost.md) measured 68.4 ms per video second for frozen scoring without QA. Fifteen video-hours per policy imply about 1.03 GPU-hours for that policy alone. The full evaluation uses 150 passes and 3,000 answers. Resolution and token density may change the estimate.

| Stage | GPU-hours |
|---|---:|
| Held-out pilot | 1–3 |
| Recent and Random | 0.8–1.0 each |
| Arrival and frozen | 0.9–1.1 and 1.0–1.2 |
| Full KV | 1.0–1.5 |
| Answers and input handling | 0.5–1.5 |
| Evaluation before retries | 5.0–7.3 |
| Evaluation with retry allowance | 5–10 |

</details>

#### Job 8. Streaming video generation

**16–39 GPU-hours including calibration.** Test subject recovery after an absence. Short Full KV references assess fidelity only.

**Match the generator.** Use MiniMax-H3 33B at 768 by 448 pixels with 16 denoising steps. Keep 18 latent frames including anchors. For two-tier policies reserve 12 recent and six older slots. Match prompts, seeds, spatial grouping, probe steps, overlap and aggregation across the timing comparison.

**Test freezing.** Compare Recent, Random history, continued updates with 0.85 decay and whole-frame scores pooled across layers from the next chunk and then frozen. Check that older scores stay fixed and that each retained candidate receives the intended observation window. Use Full KV only for length-matched short references.

**Separate calibration from evaluation.** Time two separate six-chunk calibration prompts under four bounded policies (eight runs). Choose one feasible length of 12 to 16 chunks before inspecting outcomes. Run five matched pairs of continuous and return prompts under four policies (40 runs), with a shared seed within each pair.

**Measure reappearance.** Introduce a subject after the pinned frame. Keep it absent beyond the protected span and request its return without repeating its attributes. In the paired control the subject remains visible. Predefine attributes, score blind to policy and count missing returns as failures. Arrange a scorer before the full run. Report each pair, continuity, peak memory and latency.

**Interpret the comparison.** Compare frozen with Recent for practical benefit and with decay for the effect of stopping updates. Report short-reference fidelity separately. Five pairs support an exploratory result only.

<details>
<summary>Job 8 GPU breakdown</summary>

| Stage | GPU-hours |
|---|---:|
| Verify score freezing, eviction and capacity | 1–2 |
| Eight calibration runs | 2–4 |
| Forty bounded generations | 8–20 |
| Short Full KV controls | 3–8 |
| Evaluation and retries | 2–5 |

</details>

#### What the paper can claim

Reserve one 0.75-page application slot. Schedule both studies independently. Decide placement on 30 December using protocol validity, coverage, relevance and space before comparing policy gains. If both qualify, include both if they fit or put the secondary study in the appendix. If neither qualifies, return the space to Sections 4 and 6. Report completed negative and mixed results regardless of placement.

Screen results concern synthetic delayed recall. They do not establish autonomous agent performance. H3 results concern the tested prompt pairs. Without a matched frozen run, cite external work only as background.

<a name="handoff"></a>

## Submission timeline and proposed owners

Proposed responsibilities and internal milestones use Melbourne time (AEDT). Check the [task board](../tasks/README.md), [active work](../experiments/RUNNING.md) and [ledger](../experiments/ledger.csv) before claiming work.

| Target | Proposed lead | Completion checklist |
|---|---|---|
| 26 Dec | Bryan and Yue | Agree on claims, name, priorities and compute. Confirm authors, portal requirements and cluster availability. |
| 26–27 Dec | QA lead | Reconcile the 48 + 55 partitions, 103 unique videos and 1,549 question IDs. Check duplicates, answer orders, both cluster estimates and the paired DeltaS comparison. File ovo-161. |
| 27 Dec | Job 4 lead and independent reviewer | Confirm variants, ticket, code review, smoke criteria, logging cost and launch decision. Prepare screen seeds, H3 prompts and the delay join. |
| 28 Dec | Screen and H3 leads | Pilot both independently. Check OCR, cache isolation, H3 score invariance, available hardware and projected cost by 18:00. Circulate the QA draft. |
| 29 Dec | Application leads | Run each approved evaluation that passed its pilot. Keep separate manifests, predictions and failure logs. |
| 30 Dec | QA and analysis leads | Recover failed shards, produce timing and age plots, verify denominators and choose §7 placement and finish scoring. Stop adding conditions. |
| 31 Dec | Experiment leads | Finish runs by noon. Freeze evidence by 18:00. Archive configuration, job IDs, predictions, analysis commands, tables and uncertainty. |
| 1–3 Jan | Authors | Independently reproduce headline numbers, check limitations and anonymity, inspect the compiled PDF, submit by noon on 3 Jan and verify receipt. |

For new work, follow the [repository workflow](../AGENTS.md). GPU operators should use the [handoff runbook](../tasks/GPU_HANDOFF_2026-12-23.md) and [tracking issue](https://github.com/RenaGao/streaming_memory_training/issues/20). Keep raw outputs on the cluster. When a result changes, update its authoritative report and ledger first, then refresh the status, source link, compute estimate and date here.
