# T022 — Final tests of first-impression memory

Status: Incomplete · Priority: High · Category: evaluation, controls and diagnosis · ovo-185 to 189 · [GPU queue](ACL27_FINAL_GPU.md) · [#20](https://github.com/RenaGao/streaming_memory_training/issues/20)

## 0. Claim and decision

direction: evaluation, controls and diagnosis
level: 2
new evidence: Separate timing transfer from architecture-specific allocation by repeating within-model comparisons on Qwen3-VL and Gemma.

Prior check: ovo-182 tested timing on Qwen3.5-9B. ovo-179/180 established Gemma QA baselines. ovo-115 has 4B Frozen in original order. ovo-171 lacks 9B DSorig. ovo-184 leaves interference confounded with session identity.

| Rank | Study | Test and decision |
|---|---|---|
| 1 | ovo-187 | Qwen3-VL Frozen vs Random and Arrival. Check Sum and Recent separately. |
| 2 | ovo-186 | Gemma Frozen vs Arrival, Sum and latest Rescore. |
| 3 | ovo-188 | Match DSorig to ovo-171 by question and option order on all 900 videos. |
| 4 | ovo-185a | Run Random and Arrival only. Match original-order predictions to ovo-115 Frozen. Label as cross-run. The diagnostic changed one wrong choice, with 9/14 correct on both runs. |
| 5 | ovo-185b | Estimate separate 27B gains over Arrival and Random. |
| 6 | ovo-189 | Pair both activity conditions by session and estimate change in the Frozen–Arrival gap at 30 minutes. |

Use four cyclic orders for new QA runs. Cluster 10,000 paired bootstrap draws by video or screen session. Report effects and 95% intervals including nulls and reversals. Restrict transfer claims to supported contrasts. Withhold incomplete, incompatible or failed comparisons. No new training or model selection. See the [overview](../docs/ACL_2027_OVERVIEW.md) for budgets and paper decisions.

We expect the timing effect to persist across models. The first two studies test that expectation independently of the new baseline and size estimates.

| Outcome | Interpretation and next step |
|---|---|
| Frozen improves over Arrival and Sum | Report support for waiting and stopping on that model. |
| Only Random is beaten | Limit the claim to useful selection. |
| Ties or reversals | Give intervals and report the boundary of transfer. |
| Failed controls or incomplete coverage | Hold that contrast and diagnose from the returned logs. |

## Checks

Run scripts/acl27/test_cpu.py and test_final.py with the repository on PYTHONPATH. Job 6a uses the reviewed diagnostic from 9c8de35. The archive agreement check failed, and the authors approved the cross-run comparison. All other jobs retain their smoke gates. Return predictions and logs to the paper team.

## Prior check output

```text
groups: experiments/direction_groups.csv (11 groups); unmapped labels: {'scoring signal vs what the question reads': 1, 'LC6 question-time read': 4, 'second model family (Gemma 4)': 3, 'LC3 first-impression window': 1, 'evaluation, controls and diagnosis': 5}
ledger rows 260, attempts 206; columns direction/level: yes, bar_met: yes
ok   latest run of failed attempts (whole ledger): 0
BLOCK direction 'trained memory and modules': 14 failed attempts in a row (ms-30, ms-31, ms-33, ms-34, ms-42, ms-46, ms-47, ms-49, ms-50, ms-53, lvu-03, ms-55, ovo-58, ovo-59); no new proposal at level <= 3; go to level 4 or close it in closed.md
BLOCK direction 'LC4 ranking at the cut-off': 7 failed attempts in a row (ms-54, ovo-03, ovo-06, ovo-07, ovo-46, ovo-47, ovo-50); no new proposal at level <= 1; go to level 2 or close it in closed.md
ok   direction 'LC6 question-time read': latest failed run 2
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
proposal: direction 'evaluation, controls and diagnosis', level 2, new evidence: given
WARN similarity 0.19  ledger ovo-176 (kept on a second model family: frozen score and per layer / KV head selection; last owning layer needs no store (no loss, not a gain); the Qwen layout rule 'first half at 2x' does not transfer; equal budget per owning layer is the best layout tested on Gemma): gemma-2: which parts of the Later-Use Memory design carry ov
WARN similarity 0.18  ledger ovo-162 (current window kept (no window or per-token rule beats it; all within ~1 point); rescore killed; sum and half-life below base in original order; own chunk only ties current on 2B: later-use premise not shown on 2B, humans decided 2026-12-24 to test it on 9B (ovo-163)): T004: scoring-window sweep on Qwen3.5-2B (11 rules for which
WARN similarity 0.17  ledger ovo-166 (diagnostic: rank settles, half-life, per head go to T004 (ovo-162) as streams; 8-s fixed window dropped (same memory as current)): T009 + T012: how attention to a token behaves in its first s
```
