# Paper team only — GPU return checks

The external operator runs the commands in [ACL27_GPU.md](ACL27_GPU.md) and returns raw outputs. We own all decisions, analysis, debugging, figures, grading and research records. Jobs 1–3 already have completion reports in #20. Audit the two Job 1 submissions separately and deduplicate by video and question ID before using them. The 9B LVBench headline remains provisional.

| Ticket | GPU work | What we inspect before releasing the next stage |
|---|---|---|
| [T019](T019_job4.md) · ovo-182 | Job 4, 46–62 h | Three passing prefixes, reference parity, no budget error, overlap, trace size and throughput. Confirm the full release in #20 under the existing team go/no-go rule. |
| [T021](T021_job9.md) · ovo-184 | Job 9, 6–13 h | Readability, blank controls, state parity. After that, release one held-out pilot. Check runtime and Full KV coverage before releasing sessions 0–29. |
| [T020](T020_job8.md) · ovo-183 | Job 8, 16–39 h | Frozen score trace and 18-frame selected history. Release calibration before references or main. Check VRAM including pending frames, subject visibility, true absence, scorer availability and throughput. Fix a single length before viewing policy gains. |

Total estimate 68–114 GPU-hours, planning envelope 145 with reserve. Release only non-overlapping parts. Do not charge internal CPU analyses against the GPU handoff. Keep the optional capacity and DeltaS subset outside this release.

## Team commands

Use the returned commit directory as ROOT. Run from the source checkout with Python and NumPy. Each command is independent.

```bash
python scripts/acl27/team.py "$ROOT" read
python scripts/acl27/team.py "$ROOT" job4
python scripts/acl27/team.py "$ROOT" job9
python scripts/acl27/team.py "$ROOT" blind --dest /private/ratings
```

The paired summaries give original-order accuracy, order mean, percentage-point gaps, flips and 95% video/session bootstrap intervals. Use the project evaluation workflow for formal inference, including paired randomisation and Holm adjustment for the three timing contrasts. No significance decisions are automated here.

### Job 4 traces

Each NPZ records positional IDs for each policy in `<policy>_ids[layer,head,slot]`. The `layers` vector maps rows to model layers. The base trajectory saves `scores[own_or_later,layer,head,token_id]`, with own at 0 and subsequent attention at 1. Use `exit_second >= 0` for eligible tokens. Prefix and unfinished recent entries have no final later score. The zero-based birth chunk, absolute chunk spans and prefix length identify age and position. Lag rows are summed attention and contributing token-head counts. Use these for the age curves and within-chunk disagreement comparisons in the [overview](../docs/ACL_2027_OVERVIEW.md). Full-history diagnostic traces are outside the model cache. Do not use these jobs as a memory benchmark.

### Job 9 inputs

The committed ZIP contains rendered browser pixels, an event sequence and answer keys. Session indices 0–29 are evaluation only. Seeds 71030–71033 are held out. The five facts disappear at second 8. Each subsequent event lasts five seconds with the capture sampled twice per second. Screens are sampled from one of two fixed banks of 120 layouts, so the 30 sessions are scripted and reuse distractor material. Report that limitation. During scoring, use the frozen-minus-Recent contrast at 30 minutes first. Investigate above-chance blank responses for leakage before release. The blank test is not expected to yield zero correct guesses.

### Job 8 grading

Share only the shuffled ratings folder. Keep the sibling private mapping inaccessible to the scorer. Assign each clip binary ratings for presence at introduction, absence during the intervening scene, presence at the end, matching colour and matching accessory relative to the first clear view. Mark failed returns as zero for both attributes. Flag failed introductions and failed absence separately, keep every outcome and describe continuity in notes. Report each paired outcome, with short-reference fidelity kept separate. All subjects are fictional objects. No participant recordings are required.

The pinned upstream implementation scores the newest chunk during the following denoising pass, evicts down to 18 selected frames, then appends the fresh chunk. Up to 35 frames may therefore be resident. This is not a strict 18-frame peak. Do not advertise it as such. Hold the full release if the measured working set or protocol is incompatible with the experiment.

## Verification before handoff

Independent source review compared the Qwen implementation with m161/m162 and the H3 adapter with 781fd16. CPU review simulations matched the six Qwen variants with archived m162 on constant and variable chunk widths. Review caught a screen assignment confound and cache edge cases. The regenerated bank balances highlighting within each activity group and fact type to 7/8. The implementation handles multiple exits and changes in remaining capacity. The H3 smoke spans five chunks and resumes only with complete saved artefacts. Recheck locally with the pinned H3 checkout:

```bash
PYTHONPATH="$PWD:$H3_CODE" python scripts/acl27/test_cpu.py
```

No checkpoint inference was performed locally. GPU smoke parity, actual memory, latency and dependency compatibility remain unverified. Keep these checks separate from the experimental findings.
