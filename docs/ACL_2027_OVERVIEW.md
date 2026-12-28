# One Glance, a Thousand Frames: First-Impression Memory for Streaming Models

**ACL 2027 · 27 December · Submission 4 January**

[GPU runbook](../tasks/ACL27_FINAL_GPU.md) · [Issue #20](https://github.com/RenaGao/streaming_memory_training/issues/20) · [Study protocol](../tasks/T022_final.md)

## Final GPU queue

**Only Job 6a needs a new launch.** Run the two 4B controls on available workers. Job 6b is already running. Jobs 10, 11, 12 and 9c have returned. The table shows planning estimates in original priority order.

| Rank | Priority | Job | Section and decision | New main runs | GPU-hours | Cumulative |
|---:|---|---|---|---|---:|---:|
| 1 | P0 | 11 | §5 · Does a dense attention decoder benefit? | Qwen3-VL-8B · Frozen, Recent, Random, Arrival, Sum | 40–80 | 40–80 |
| 2 | P0 | 10 | §5 · Does the timing result transfer to shared KV? | Gemma 4 E4B · Frozen, Arrival, Sum, latest Rescore | 20–30 | **60–110** |
| 3 | P1 | 12 | §5 · Fill the 9B Video-MME baseline | Qwen3.5-9B · DeltaS on all 900 videos | 35–60 | 95–170 |
| 4 | P1 | 6a | §6 appendix · Complete the 4B comparison | Qwen3.5-4B · Random, Arrival | 18–22 | 113–192 |
| 5 | P1 | 6b | §6 appendix · Test the large endpoint | Qwen3.5-27B · Frozen, Random, Arrival | 60–100 | **173–292** |
| 6 | P2 | 9c | §7 appendix · Does similar activity interfere? | Qwen3.5-9B · Frozen, Arrival with activity reversed | 4–8 | **177–300** |

**P0 covers the main transfer claim. P1 fills a baseline and extends the size comparison. P2 is exploratory.** Assign spare workers down the list once higher ranks are covered or blocked. Estimates include smoke tests. Pause any job projected to exceed its range.

**[Job 8 GPU work is complete](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8117409914).** All 40 H3 clips returned. The main run took 14.606 GPU-hours on H20s. The full six-job planning estimate is **177–300 GPU-hours**. No H3 reruns, 2B or 9B size repeats, 0.8B run or capacity sweep are scheduled.

**Writing can proceed now.** [Job 4](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8099529541) and [Job 9](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8095260683) have completed GPU runs for timing and screen recall. The main unresolved data issue is the historical 9B LVBench merge. Keep all new results pending until the paper team checks coverage, controls and paired predictions.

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
| Qwen3-VL-8B | Store older entries across all 36 decoder layers. |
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

## 4. Why a Short Observation Window?

**Does it help to wait, and does it help to stop?** Job 4 changes only the scoring schedule on Qwen3.5-9B. The same 103 LVBench videos, 1,549 questions and eight-second reference support every contrast. These original-order estimates use paired video intervals. The protected region typically covers about eight seconds. Positive differences favour Frozen.

| Schedule | Accuracy (%) | Frozen minus schedule (points, 95% interval) |
|---|---:|---:|
| Frozen after 8 s | 56.29 | Reference |
| Arrival only | 54.10 | +2.19 [0.45, 3.93] |
| Running sum | 54.29 | +2.00 [0.13, 3.85] |
| Latest second | 44.93 | +11.36 [8.86, 13.87] |
| Frozen after 1 s | 54.81 | +1.48 [−0.33, 3.30] |
| Frozen after 4 s | 56.10 | +0.19 [−1.02, 1.40] |

**Interpretation.** Waiting and freezing each help here. Four and eight seconds are close in original order. Averaging four orders gives Frozen a 1.16-point advantage over four seconds [0.34, 1.98]. The oldest minus newest fifth of eligible tokens differs in retention by +12.14 points for Sum, −13.99 for latest Rescore and −0.37 for Frozen. A fixed window limits both biases. The disagreement analysis leaves distraction filtering unresolved. Keep it as a hypothesis.

**Writing task.** Show the timing contrasts and age curves together. Move shorter windows, the 2B attention decay diagnostic and the 9B voter restriction to the appendix. With timing isolated on one model, §5 asks which benefits survive a change of architecture.

## 5. Does First-Impression Memory Generalise Across Models?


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

**Remaining tests.** Job 11 uses a dense Qwen3-VL decoder. Job 10 uses Gemma’s shared KV owners. Compare Frozen with Arrival and Sum within each model. Compare against Random separately wherever available. Qwen3.5 reconstructs sampled attention, Qwen3-VL uses causal queries and Gemma pools native reader attention. These protocols cannot isolate a pure architecture effect.

**DeltaS.** The local 9B LVBench score is 47.6% pending audit. Job 12 fills the missing 9B Video-MME cell only after full coverage and alignment to ovo-171. Mark it pending until then. Gemma and Qwen3-VL lack the required DeltaNet state, so mark those cells N/A. Keep published values and the 2B run separate.

**Author audit.** The 62-video return overlaps the 69-video return and predictions differ. Recover the missing 34 videos (510 questions) and identify compatible runs before pooling. Keep Job 4’s paired reference separate from the historical table. If recovery fails, report only verified coverage.

Both families gain more on LVBench. Does a longer stream really require remembering older evidence?

## 6. How Long Can a First Impression Last?

How long after a detail disappears can the model still answer a question about it?

Once the last frame containing a detail leaves the Recent cache, we expect recall to decline. If the first few seconds help identify useful details, frozen scoring should retain an advantage over Random even at longer delays.

**Stream duration.** The predictions from §5 show a larger advantage on longer Video-MME clips. Each row compares First-Impression Memory with Random in percentage points.

| Model | Short | Medium | Long |
|---|---:|---:|---:|
| Qwen3.5-9B | 0.0 | +1.9 | +4.6 |
| Gemma 4 E4B | +0.1 | +2.8 | +4.6 |

**Evidence delay.** On LVBench, Qwen’s estimated gain stays between 7.6 and 8.0 points across duration groups. Consider two questions at the end of the same hour-long video. One asks about minute 58, the other about minute 5. They require two and 55 minutes of recall respectively, assuming the details never reappear. Grouping by duration puts both questions in the same row.

**[Cost, ovo-164](../experiments/ovo_bench/reports/164_2026-12-25_scoring_cost.md).** Across five videos of 30–140 minutes, 9B peak memory stayed at 19.6 GB while Full KV grew from 26.6 to 54.9 GB. Scoring and selection took 14.0 ms over 54.4 ms of encoding per one-second chunk. The 25.7% overhead used the fallback kernel.

**Preliminary delay result.** On the 69-video return, the ≥60-minute delay bin contains 258 questions from 42 videos. Frozen gains 8.53 points [4.47, 12.81] over Random and 15.89 [10.80, 21.10] over Recent. Verify the last annotated evidence span and matched IDs before extending this result to the benchmark. Report video and question counts per bin.

**Appendix on model size.** Test whether waiting helps independently of beating Random. Reuse the separate 2B and 9B contrasts with their own references. At 4B, compare new original-order answers against archived ovo-115 Frozen (877/1,549, 56.62%) from the A100 run. The [H20 diagnostic](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8134613296) reproduced 13/14 answers. Question 3021 changed from C to B, both wrong. Both runs scored 9/14. Label this as a cross-run comparison and treat small differences cautiously. Only the new controls have four answer orders. At 27B collect all three policies together. Report reversals and uncertainty. These runs cannot establish a monotonic scaling law.

Annotated evidence can reappear. Section 7 controls the absence directly.

## 7. Beyond Video QA — Remembering Across Streaming Applications

**Can the model recall a detail after it disappears?** Job 9 uses 30 scripted sessions, five facts per session and probes at 1, 5, 15 and 30 minutes. Every question reads an isolated state. Resample sessions together across policies and delays. The 600 answers per policy cover 150 distinct facts.

| 30-minute accuracy | Frozen | Arrival | Recent | Random | Full KV |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B (%) | 94.67 | 98.00 | 20.00 | 46.67 | 90.00 |

**What the result supports.** Frozen beats Recent by 74.67 points [66.67, 82.00]. Arrival leads Frozen. All five losses against Arrival occur with similar activity and there are no wins. Job 9c switches similar and unrelated activity for each target session and reruns only Frozen and Arrival. Compare the change in their gap at 30 minutes within session. Treat this as exploratory.

**Does retaining the introduction help a generated subject return?** Job 8 produced all 40 MiniMax-H3 clips. Each of five subjects has a continuous and a return prompt under four policies, with the same seed for that subject. In the return script, eight garden chunks intervene before the final scene. The model receives the object name again without its colour or accessory. Two short Full KV references cover calibration only.

**What the cache retained.** Immediately before the last chunk, count selected latent frames from introduction chunks 2–3 (indices 17–50). Each policy keeps 18 selected frames. The working set reaches 35 with the incoming chunk. Numbers below count frames, not correct returns.

| Policy | Bicycle | Suitcase | Truck | Teapot | Backpack | Cases with ≥1 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 2 | 3 | 2 | 2 | 0 | 4/5 |
| Recent | 0 | 0 | 0 | 0 | 0 | 0/5 |
| Decay (0.85) | 2 | 1 | 2 | 1 | 1 | 5/5 |
| Random | 0 | 2 | 1 | 0 | 1 | 3/5 |

[Trace audit](../scripts/acl27/audit_job8.py) verifies the 51 records and logs across both revisions, schedules, matching, frame inventory and cache limits. Peak allocated memory including decode reached 23.05 GB. Main inference took 11.803 GPU-hours. Frozen retains more introduction frames in total than Decay (9 vs 7), but covers fewer subjects. Neither count establishes visual fidelity.

**Preliminary visual review.** An AI review sampled 18 frames per clip, including one from each intervening chunk, plus closer checks of ambiguous views. The 40 clips were shuffled and policy labels were joined after scoring. The subject appeared at introduction in all clips. The sampled middle frames followed the intended presence or absence condition. These are exploratory counts pending independent full-clip review.

| Policy | Object after absence | Colour | Specified accessory | Both after absence | Both in continuous control |
|---|---:|---:|---:|---:|---:|
| Frozen | 5/5 | 2/5 | 0/5 | 0/5 | 3/5 |
| Recent | 4/5 | 1/5 | 0/5 | 0/5 | 3/5 |
| Decay | 4/5 | 1/5 | 0/5 | 0/5 | 3/5 |
| Random | 4/5 | 0/5 | 0/5 | 0/5 | 3/5 |

The final prompt names the object. Frozen’s one extra category match is a black kettle for the green teapot. Its blue suitcase has a pale hanging strip that does not clearly match the yellow tag. Missing or unclear attributes score zero. Shadows, camera distance and cuts limit visibility. The comparison cannot establish a generation advantage or isolate memory loss.

**Space decision.** Lead §7 with screen recall. Keep H3 as an exploratory appendix result. Before citing visual scores, obtain independent blinded full-clip ratings, report all five pairs and flag uncertain cases. No further GPU runs are needed.

## 8. Conclusion

A brief observation can guide retention for much longer. The evidence for retaining history is stronger than the evidence that waiting always improves selection. State where Arrival remains competitive.

## Author checklist

- **27–29 December** · Draft §§1–4 and the screen result. Resolve the 9B merge and check the new GPU returns by rank.
- **30 December** · Decide which matched applications fit §7. Freeze primary tables with explicit coverage and baseline labels.
- **31 December–2 January** · Finalise paired intervals with 10,000 video or session bootstrap draws. Complete implementation details, references and limitations.
- **3–4 January** · Check anonymity, figures, page count and submission files. Confirm the venue time zone.
