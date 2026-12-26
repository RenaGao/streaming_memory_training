# One Glance, a Thousand Frames: First-Impression Memory for Streaming Models

**ACL 2027 · Collaborator briefing · 26 December 2026 · Evidence snapshot from `dev` at `a895be3`**

[Decisions](#decisions-before-launch) · [Intro](#core-idea) · [Method](#method-and-cache-settings) · [Pages](#eight-page-plan) · [Status](#section-status-and-job-numbers) · [Budget](#gpu-budget-and-priorities) · [§4 Timing](#section-4-why-a-short-observation-window) · [§5 Models](#section-5-does-first-impression-memory-generalise-across-models) · [§6 Delay](#section-6-how-long-can-a-first-impression-last) · [§7 Applications](#section-7-beyond-video-qa-remembering-across-streaming-applications) · [Timeline](#submission-timeline-and-proposed-owners)

## Decisions before launch

> **First, audit the Qwen3.5-9B LVBench result and agree on the Job 4 comparison.** The [GPU runbook, §5a](../tasks/GPU_HANDOFF_2026-12-23.md) still marks Job 4 **not ready**. This overview does not authorise a launch.

| Decision or deliverable | Current state | Next action |
|---|---|---|
| 9B main result, [T003 / #5](https://github.com/RenaGao/streaming_memory_training/issues/5) | Two partitions reported in the paper plan. No final ovo-161 ledger row | Reconcile IDs and predictions, then publish the report and ledger entry |
| Job 4, ovo-182, [handoff #20](https://github.com/RenaGao/streaming_memory_training/issues/20) | Planned. The runbook and proposed variants differ | Agree on the list, update the ticket and runbook, review the code and pass the smoke checks |
| Collaborator GPUs | [Budget request](#gpu-budget-and-priorities) awaiting approval | Confirm the allocation, hardware, time limits and available workers |
| §7 applications | Both studies are planned. Neither has run under this protocol. | Prepare both pilots for 28 Dec. Decide what fits on 30 Dec. |
| Manuscript | Sections 1–3 and completed QA results can be drafted now | Freeze evidence on **31 Dec**, aim to submit **3 Jan** ahead of the [4 Jan ARR deadline](https://aclrollingreview.org/dates) |

<a name="the-paper-in-brief"></a>

<a name="core-idea"></a>

## 1. Introduction — Remembering Beyond the Immediate Context

**Can a few seconds of observation tell a model what to remember half an hour later?**

A desktop assistant watches a user review several invoices, close the documents and spend the next hour working in other applications. Then the user asks, “What was the total on the first invoice?” By the time the assistant knows which detail matters, the only screen showing it may be long gone.

Continuous desktop assistants such as [OpenAI Skydive](https://openai.com/index/meet-skydive/) make this a practical problem. We see the same challenge in LVBench, where a viewer asks about two children’s hair colour at the end of a 64-minute video. **A streaming model must decide what to remember before it knows what it will be asked.**

Deciding immediately misses what happens next. Counting attention indefinitely gives older details more chances to accumulate votes. Judging everything against the latest scene risks discarding a useful detail as soon as the scene changes.

A striking detail may attract attention for an instant, while an ordinary one may become important as the scene unfolds. The next few seconds could help distinguish the two.

**First-Impression Memory** gives each visual token a short observation window just after it arrives. We add up the attention it receives from the next few chunks, then freeze its score. A higher-scoring token can still take its place.

**The time needed to judge the importance of a detail may be much shorter than the time for which it remains useful.**

**What we know.** On LVBench, the estimated gain over random retention is 7.8 percentage points for Qwen3.5-9B (audit pending) and 8.2 for Gemma 4 E4B. Both models also improve on Random on Video-MME.

**How the argument develops.** We first test why the timing rule might work (§4), then ask whether its benefits transfer across models (§5). The central test is whether a detail selected in seconds can still help tens of minutes later (§6). Screen recall and video generation let us control when that detail disappears and when it is needed again (§7).

## 2. Related Work

The key distinction is **which observations determine a token’s score**. An arrival rule uses the first glimpse. A running total uses the token’s entire history. A moving window uses the latest scene. First-Impression Memory ties the window to each token’s arrival. The diagram below shows how those choices differ for a single token.

<a name="method-and-cache-settings"></a>

## 3. Framework Design

Each column represents a chunk. An X marks a chunk whose queries contribute to the score. The three-chunk window is illustrative.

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

The rule makes two choices that we can test separately. It waits for later observations before judging a token, and it stops revising that judgement after a short window. How much does each choice contribute?

<a name="paper-outline"></a>

## Eight-page plan

| Section | Pages | Main question or writing task | Evidence to show once |
|---|---:|---|---|
| 1. Introduction — Remembering Beyond the Immediate Context | 1.00 | Why decide before knowing the question? | Timing diagram and audited QA headline |
| 2. Related Work | 0.50 | When does each prior rule update importance? | Arrival, accumulation, latest-context scoring and generation |
| 3. Framework Design | 1.25 | What freezes and what can still be evicted? | Score equation, lifecycle and model-specific layout |
| 4. Why a Short Observation Window? | 1.50 | Does waiting help? Does freezing help? | One paired 9B study, age curves and concise voter and fade evidence |
| 5. Does First-Impression Memory Generalise Across Models? | 1.25 | Does the rule transfer across architectures? | Whole-benchmark table and wrong-video control |
| 6. How Long Can a First Impression Last? | 1.25 | Can a detail selected in seconds help minutes later? | Delay, stream duration and cost figure |
| 7. Beyond Video QA — Remembering Across Streaming Applications | 0.75 | Does the method help after a detail disappears? | Screen recall and H3 subject recovery, placement open |
| 8. Conclusion | 0.25 | What can a brief observation tell us about long-term usefulness? | State the strongest supported finding and its limits |
| Editing and float allowance | 0.25 | Keep within eight pages | Reclaim §7 space if no matched demonstration finishes |

Keep one argument per results section. Appendix A holds timing diagnostics, B the layout and baseline controls, C the delay and cost details, D the screen protocol and E the H3 protocol. Keep scheduling, budgets and internal links out of the submitted paper.

<a name="evidence"></a>

## Section status and job numbers

- **§** identifies a paper section. **Job** identifies planned work. Jobs 8 and 9 both contribute to §7.
- **ovo-** identifies an experiment in the repository. **T** and **#** refer to a task and its GitHub issue.
- **First-Impression Memory** is the proposed name. Search for **Later-Use Memory** or `base` in code and reports. Bryan and Yue still need to confirm the title and claims.

| Paper section | What changes | Priority and work | Current status |
|---|---|---|---|
| [§4 Timing](#section-4-why-a-short-observation-window) | Which queries vote and when scoring stops | P0 · Job 4 (ovo-182) | Voter results available. Agree on timing variants before launch. |
| [§5 Cross-model video QA](#section-5-does-first-impression-memory-generalise-across-models) | Model family and benchmark | P0 · Audit ovo-161 | Four evaluations available. Check the Qwen LVBench partitions using existing predictions. |
| [§6 Long streams](#section-6-how-long-can-a-first-impression-last) | Duration, evidence delay and measured costs | P0 · CPU analysis | Join LVBench timestamps and predictions. Job 5 is optional. |
| [§7 Screen memory](#section-7-beyond-video-qa-remembering-across-streaming-applications) | Delay after removal | P1 · Job 9 | Pilot pending. Automatic evaluation. |
| [§7 Generation](#section-7-beyond-video-qa-remembering-across-streaming-applications) | Subject absence | P1 · Job 8 | Pilot pending. Arrange blinded scoring. |

<a name="compute"></a>

## GPU budget and priorities

**Request 145 GPU-hours for P0 and P1.** Adding a 25% reserve to the upper estimate of 114 hours gives 143 whole hours after rounding up. The request rounds that figure up to the next five hours. Job 4 takes priority if capacity is limited.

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

<a name="section-4-timing"></a>

### Section 4. Why a Short Observation Window?

**P0 · Job 4 (ovo-182) · Awaiting agreement on variants**

#### Question and current evidence

Does waiting for the next few seconds improve a decision made on arrival? Once those seconds have passed, does it help to stop updating the score?

A detail that catches the eye may turn out to be a distraction. The next few seconds could help the model tell the difference. Freezing tackles a separate problem by giving older and newer tokens comparable opportunities to collect attention.

The existing experiments tell us which tokens should contribute and how quickly attention fades. Neither settles the timing question on 9B.

- **[9B voters, ovo-173](../experiments/ovo_bench/reports/173_2026-12-25_salience_votes_9b.md).** We ranked visual tokens by how much attention they received from other tokens in the same second. Letting only the top quarter vote reduced accuracy by 2.45 points [−4.14, −0.78] compared with a random quarter.
- **[2B timing, ovo-162](../experiments/ovo_bench/reports/162_2026-12-24_window_sweep_2b.md) and [fade, ovo-166](../experiments/ovo_bench/reports/166_2026-12-09_attention_course_first_impression.md).** Attention faded over a median of six seconds. Arrival-only scoring led the eight-second window by 0.45 points, but the interval [−1.03, +1.98] allows either policy to win. The [answer-order diagnostic](../experiments/ovo_bench/reports/167_2026-12-10_first_option_check.md) motivates reporting four orders.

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

The timing experiment holds the model fixed so that we can isolate the effect of the observation window. We now reverse the comparison. If we keep the scoring rule fixed and change the model, does it still select useful information?

<a name="section-5-generalisation-across-video-qa-models"></a>

<a name="section-5-cross-model-video-qa"></a>

### Section 5. Does First-Impression Memory Generalise Across Models?

**P0 · Audit ovo-161 · No new full-benchmark run required**

#### Question and current evidence

Does the timing rule still help when the model architecture changes?

We keep the timing rule and average memory budget fixed while adapting the storage layers to each model. Each policy sees the video once, before any question appears. All questions about that video then use the same cache.

The comparison that matters is **how much each model gains over its own baseline**. We match videos, questions and answer orders within each benchmark so differences in the models’ raw abilities do not determine the result.

**Results and provenance.** Accuracy is in percent. Gains are percentage points over token-level Random, with 95% video bootstrap intervals. Compute differences from predictions before rounding.

| Model | Dataset | Recent | Random | Ours | Gain over Random | Full KV | Status |
|---|---|---:|---:|---:|---|---:| --- |
| Qwen3.5-9B | LVBench | 38.2 | 48.7 | 56.6 | +7.8 [5.9, 9.9] | 59.6 | **Audit needed** |
| Qwen3.5-9B | Video-MME | 65.0 | 71.4 | 73.6 | +2.1 [1.1, 3.1] | 74.9 | Reported |
| Gemma 4 E4B | LVBench | 28.7 | 34.3 | 42.5 | +8.2 [5.7, 10.7] | 40.4 | Reported |
| Gemma 4 E4B | Video-MME | 50.6 | 54.1 | 56.6 | +2.5 [1.2, 3.8] | 55.7 | Reported |

LVBench has 103 videos and 1,549 questions. Video-MME has 900 videos and 2,700 questions without subtitles. The question arrives at video end. Both Qwen Full KV references came from separate jobs. The LVBench reference covers only 1,533 questions. Report that gap descriptively unless recomputed on matched IDs.

**Findings.** Both models gain more over Random on LVBench than on Video-MME. On Video-MME, Qwen finishes 1.3 points below its separate Full KV reference. Gemma’s paired difference from Full KV on Video-MME is +0.8 points [−0.2, +1.9], so the direction remains uncertain.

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

**[Gemma controls, ovo-176](../experiments/ovo_bench/reports/176_2026-12-19_gemma4_design_parts.md).** Replacing the stored history with another video’s memory reduced accuracy from 42.4% to 24.5% in a separate run, a drop of 17.9 points. Sharing selections cost 3.2 points and copying Qwen’s early-layer layout cost 13.0. The corresponding 24.8-point drop with another video’s memory on Qwen awaits audit.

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

The two models gain almost the same amount within each benchmark, yet the gains differ sharply between benchmarks. Why does selection help more on LVBench? Longer videos may put more pressure on the cache, but even a two-hour video can end with a question about its final second. We need to separate the length of the stream from the age of the evidence.

<a name="section-6-scaling-to-longer-streams"></a>

<a name="section-6-stream-length-and-capacity"></a>

<a name="section-6-remembering-over-long-streams"></a>

### Section 6. How Long Can a First Impression Last?

**P0 · Evidence delay on LVBench · CPU analysis pending**

#### Question and current evidence

How long after a detail disappears can the model still answer a question about it?

Once the last frame containing a detail leaves the Recent cache, we expect recall to decline. If the first few seconds help identify useful details, frozen scoring should retain an advantage over Random even at longer delays.

**Stream duration.** The predictions from §5 show a larger advantage on longer Video-MME clips. Each row compares First-Impression Memory with Random in percentage points.

| Model | Short | Medium | Long |
|---|---:|---:|---:|
| Qwen3.5-9B | 0.0 | +1.9 | +4.6 |
| Gemma 4 E4B | +0.1 | +2.8 | +4.6 |

**Evidence delay.** On LVBench, Qwen’s estimated gain stays between 7.6 and 8.0 points across duration groups. Consider two questions at the end of the same hour-long video. One asks about minute 58, the other about minute 5. They require two and 55 minutes of recall respectively, assuming the details never reappear. Grouping by duration puts both questions in the same row.

**[Cost, ovo-164](../experiments/ovo_bench/reports/164_2026-12-25_scoring_cost.md).** Across five videos of 30–140 minutes, 9B peak memory stayed at 19.6 GB while Full KV grew from 26.6 to 54.9 GB. Scoring and selection took 14.0 ms over 54.4 ms of encoding per one-second chunk. The 25.7% overhead used the fallback kernel.

#### Remaining work

**Measure the delay.** We match each audited Qwen3.5-9B LVBench prediction to its video and question ID, then subtract the end of the last annotated evidence span from the question time. For questions with several evidence spans, the last span may understate the age of earlier clues. We therefore repeat the analysis on single-span questions and report missing or invalid timestamps separately.

**Compare like with like.** The proposed delay groups start at 0, 1, 5, 15, 30 and 60 minutes. We merge sparse neighbours using counts alone before inspecting accuracy. Each group shows question and video counts, accuracy and gains over Recent and Random with the paired intervals defined above. Where possible, we compare delays within the same video-duration group.

**Data requirement.** The analysis needs no new inference if predictions and timestamps match. If coverage is incomplete, report the exclusions and limit claims to the matched questions. A detail can also recur outside its annotated span.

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

The current evidence supports gains on long videos. A claim about recall after a particular delay needs the corresponding accuracy estimate and interval. The memory and timing figures apply to the five profiled videos and the kernel used in that run.

In natural video, a detail may reappear outside its annotated span. To test what happens during an absence, we need control over when the detail disappears and when it becomes useful again.

<a name="section-7-streaming-video-generation"></a>

<a name="section-7-video-generation"></a>

<a name="section-7-applications-of-long-term-visual-memory"></a>
<a name="section-7-beyond-video-qa-remembering-across-streaming-applications"></a>

### Section 7. Beyond Video QA — Remembering Across Streaming Applications

**P1 · Both pilots planned for 28 Dec · Manuscript placement open**

#### Question and current evidence

A desktop assistant may need to recall an invoice total after the window closes. A video generator may need to recreate the same red bicycle after a scene change. The first study controls the delay before recall. The second tests whether the timing rule transfers from understanding to generation. Both use Recent as the practical baseline. Neither has results yet.

| | Job 9 · Synthetic screen memory | Job 8 · Streaming video generation |
|---|---|---|
| Goal | Recall five facts after 1, 5, 15 and 30 minutes | Recover a subject’s appearance after an absence |
| Model and budget | Qwen3.5-9B at 2 fps, 8K entries | MiniMax-H3 33B, 18 latent frames including anchors |
| Scale | 30 scripted sessions, 600 questions per policy | Five pairs of continuous and return prompts, 40 bounded runs |
| Policies | Recent, Random, arrival only, frozen 8 s, Full KV | Recent, Random, 0.85 decay, frozen after one chunk, short Full KV references |
| Primary outcome | Automatically scored accuracy gain over Recent at 30 minutes | Recovery of predefined attributes, judged blind to policy |
| Pilot on 28 Dec | Check immediate readability (proposed ≥18/20), answer leakage and cache isolation | Verify freezing and use eight calibration runs to choose 12–16 chunks |
| Including pilot | **6–13 GPU-hours** | **16–39 GPU-hours** |

#### Remaining work

- [ ] Prepare separate tickets and independent reviews. Job 8 also needs a scorer who will not see policy labels.
- [ ] Use each pilot to check feasibility and update its cost before committing to a full run.

<a name="job-9-synthetic-screen-memory"></a>
<details>
<summary>Job 9 · Screen design, pilot checks and GPU estimates</summary>

[OpenAI Skydive](https://openai.com/index/meet-skydive/) motivates continuous desktop observation. The independent [ummInfer project](https://github.com/thinkseek/ummInfer) provides examples of scripted tasks. Our simulation tests delayed recall without requiring human recordings, annotations or grading. It does not evaluate Skydive or assume anything about its cache.

```text
Five facts disappear      Scripted activity continues for 30 minutes
         0 ──── 1 min ──── 5 min ───────── 15 min ───────── 30 min
                  ↓          ↓                ↓                ↓
               5 probes   5 probes         5 probes         5 probes
Each probe reads a copy of the state. No answer enters the stream.
```

**What the user saw.** A browser script generates 30 sessions with fictional invoices, calendars, messages and documents. In each session, five facts appear alongside plausible alternatives. For example, two invoices show different totals. A later question asks for the total on one named invoice.

**What changes.** Each fact and its alternative stay visible for the same time. We randomise their positions and balance which one the cursor highlights. All five facts disappear together after a final display. Over the next 30 minutes, 15 sessions show unrelated activity and 15 show similar documents with different values and identifiers. We check that later frames, filenames and instructions never reveal an answer. Both the highlight and interference analyses are exploratory.

**How we test recall.** At each delay of 1, 5, 15 and 30 minutes, the model answers five four-choice questions about the same facts. The alternatives have the same format as the answer, and correct positions are balanced across the set. Each question reads a fresh copy of the cache and recurrent state. Discarding that copy prevents earlier answers from serving as reminders.

**What stays fixed.** Qwen3.5-9B sees the same frames at 2 fps and the same question order under every policy. Recent, Random with fixed priorities, arrival-only scoring and the frozen eight-second rule each use the 8K budget. Full KV keeps the entire history. Each policy runs once per session with its own streaming state, although policies can share visual features.

**Screen readability.** The pilot uses separate seeds. We propose requiring at least 18 correct answers on 20 immediate Full KV questions (90%). A blank-screen control checks whether the question or options give away the answer. If the text is illegible or the control reveals a cue, we revise the displays before evaluation.

**Full-length rehearsal.** A full-length rehearsal checks when eviction begins and whether the stream state after a question matches an uninterrupted run. Token rate, peak memory and elapsed time determine the cost estimate for each policy. We record any gaps in Full KV coverage.

**How we score recall.** The main result is the accuracy difference between frozen scoring and Recent at 30 minutes. We match each response to the answer key automatically and count invalid answers as errors. Accuracy curves show all five policies at every delay.

**What counts as a sample.** Each policy answers 600 questions about 150 distinct facts in 30 independent sessions. To keep repeated measurements together, we resample whole sessions across all policies in 10,000 paired bootstrap draws for 95% intervals. The run manifest records seeds, layouts, event IDs, frame times, values, evidence intervals and answer keys.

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

<a name="job-8-streaming-video-generation"></a>
<details>
<summary>Job 8 · Generation design, blinded scoring and GPU estimates</summary>

[H3-StreamKV](https://github.com/cklxx/h3-stream-kv) demonstrates bounded generation. Before adapting it, we need to pin the revision and verify how it updates historical scores. Its published measurements do not test our frozen rule.

**What changes between clips.** Each prompt pair introduces a subject after the pinned opening frame. In one clip the subject stays visible. In the other, it disappears for longer than the protected window. The return prompt asks for the subject again without describing its appearance.

**How we compare policies.** MiniMax-H3 33B generates clips at 768 by 448 pixels with 16 denoising steps. Each bounded policy keeps 18 latent frames including anchors. Recent keeps the newest frames. The other policies reserve 12 recent and six historical slots, selecting the older frames at random, by repeated updates with 0.85 decay, or by a score that freezes after the next chunk.

**What we hold fixed.** The two scoring policies pool whole-frame attention across layers with identical spatial grouping, overlap, probe steps and aggregation. The pilot checks that each candidate receives the intended observation window and that frozen scores never change afterwards. Full KV provides a fidelity reference only for short clips of matching length.

**How we set the length.** Two six-chunk prompts under four bounded policies give eight calibration runs. Their runtime and memory use determine a common length of 12 to 16 chunks before we examine the results. Five new prompt pairs under four policies give 40 evaluation runs, with the same seed within each pair across policies.

**How we judge a return.** Before the full run, we define the attributes to check and arrange for a scorer who cannot see the policy labels. A missing subject counts as a failure. We report each pair alongside continuity, peak memory and latency.

**What the comparisons mean.** Recent tests whether storing older frames helps in practice. Decay tests whether stopping updates helps. We report short-clip fidelity separately because it cannot establish whether a subject returns with the right appearance. Five pairs support an exploratory finding only.

| Stage | GPU-hours |
|---|---:|
| Verify score freezing, eviction and capacity | 1–2 |
| Eight calibration runs | 2–4 |
| Forty bounded generations | 8–20 |
| Short Full KV controls | 3–8 |
| Evaluation and retries | 2–5 |

</details>

#### What the paper can claim

**Scope.** The screen study tests how long a fact remains accessible. H3 tests whether the same timing principle can guide what the model creates next. The five prompt pairs provide exploratory evidence only. Neither study measures autonomous agent performance.

**Placement.** On 30 December, the authors will choose what fits in the shared 0.75-page slot based on protocol validity, coverage and relevance, before comparing gains. If both studies qualify, the appendix can carry whichever results need more space. If neither qualifies, Sections 4 and 6 regain the space. We will report mixed and negative results wherever the study appears.

## 8. Conclusion

A few seconds of attention can determine which details compete for storage throughout a long stream. Across two model families, this rule improves on random retention at a fixed budget. How much waiting contributes, and how long the selected details remain useful, are separate questions for the timing and delay analyses.

**Before submission.** Replace the open questions with the measured timing contrasts and delay intervals where available. Limit any application claim to the completed comparison.

<a name="handoff"></a>

## Submission timeline and proposed owners

Proposed responsibilities and internal milestones use Melbourne time (AEDT). Check the [task board](../tasks/README.md), [active work](../experiments/RUNNING.md) and [ledger](../experiments/ledger.csv) before claiming work.

| Target | Proposed lead | Completion checklist |
|---|---|---|
| 26 Dec | Bryan and Yue | Agree on claims, name, priorities and compute. Confirm authors, portal requirements and cluster availability. |
| 26–27 Dec | QA lead | Reconcile the 48 + 55 partitions, 103 unique videos and 1,549 question IDs. Check duplicates, answer orders, both cluster estimates and the paired DeltaS comparison. File ovo-161. |
| 27 Dec | Job 4 lead and independent reviewer | Confirm variants, ticket, code review, smoke criteria, logging cost and launch decision. Prepare screen seeds, H3 prompts and the delay join. |
| 28 Dec | Screen and H3 leads | Pilot both independently. Check screen-text readability, cache isolation, H3 score invariance, available hardware and projected cost by 18:00. Circulate the QA draft. |
| 29 Dec | Application leads | Run each approved evaluation that passed its pilot. Keep separate manifests, predictions and failure logs. |
| 30 Dec | QA and analysis leads | Recover failed shards, produce timing and age plots, verify denominators, decide §7 placement and finish scoring. Stop adding conditions. |
| 31 Dec | Experiment leads | Finish runs by noon. Freeze evidence by 18:00. Archive configuration, job IDs, predictions, analysis commands, tables and uncertainty. |
| 1–3 Jan | Authors | Independently reproduce headline numbers, check limitations and anonymity, inspect the compiled PDF, submit by noon on 3 Jan and verify receipt. |

For new work, follow the [repository workflow](../AGENTS.md). GPU operators should use the [handoff runbook](../tasks/GPU_HANDOFF_2026-12-23.md) and [tracking issue](https://github.com/RenaGao/streaming_memory_training/issues/20). Keep raw outputs on the cluster. When a result changes, update its authoritative report and ledger first, then refresh the status, source link, compute estimate and date here.
