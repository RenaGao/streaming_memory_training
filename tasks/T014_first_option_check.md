# T014 — Why do 2B reads pick the first option so often on long videos? (2B vs 9B, new vs older read)

Status: **Done (ovo-167, reports/167_2026-12-10_first_option_check.md): 2B model limit, not a read-code bug**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Must** · Category (token life cycle): **evaluation, controls and diagnosis**
Stage: **approved by Bryan 2026-12-09 ("please do"); smoke passed on 2B and 9B; independent review skipped (Bryan: "the smoke test is
enough"); full run 2B 36500799, 9B 36500800 (arrays 0-1) queued under punim0478.** Experiment id: **ovo-167**. Proposer: Bryan (with Claude).
No training; diagnostic. Issue: #15. Background: issue #10 (the team's ovo-165 / 165b comments).

## 0. Claim, expected result, and what each outcome means (written before the run)
**Question.** On LongVideoBench 30–60 min, 2B picks option A 79.6% of the time when the truth is A 14.8% (ovo-165). Order-averaged
scoring changes several conclusions. Is this the 2B model guessing "A" when lost in a long context, or the read code used by every
2B table (`m90lib.qpass`, explicit-mask attention + bf16 letter scores)?
**Known before the run.** The 9B LVBench files of T001 (full KV, older read through flash attention) show no first-option preference:
A picked 18.1% vs truth 24.8%; exact ties 3.7% and splitting them moves accuracy by 0.2 points, so ties do not explain it.
| Outcome | Meaning | Action |
|---|---|---|
| 9B new read unbiased, 2B biased | a 2B model limit | report order-averaged scores alongside the original order in every 2B table |
| new read biased, older read not, on the same cache | a bug in the read code | fix before T004 / T003 results are used; T004 answers are redone |
| both reads biased on 2B and 9B | shared setup (prompt / positions) | inspect the prompt and position ids before any more runs |

## 1. Setup
- 10 LVBench videos ≥ 60 min, picked at evenly spaced length quantiles; all their questions; 4 cyclic option orders.
- Streams: Later-Use Memory (base) and Random, same layout and memory size, plus question only. Same code for Qwen3.5-2B and 9B.
- Reads per stream, question and order: the 2B tables' read (qpass, bf16 letters); the same pass with float32 letter scores; the older
  9B read (model's own flash attention path, same cache, suffix and positions); letter probability and top token.
- Smoke checks: `stream150_base_eq_stream100` true; `rd_diag_eq_rd` all reads equal.

## 2. Code (`experiments/ovo_bench/`)
`m167.py` (stream150 / bsel / rd / rot run verbatim from `m156.py`), `m167.slurm` (env `MEMC_MODEL`, `OUT`, `NPARTS`, `ARGS`),
`an167.py` (CPU table: share of answers in slot A over 4 orders and at the original order, accuracy original and order-averaged,
ties, letter probability, top token not a letter, new-vs-older agreement, slot-A share by video length).

## 3. Runs
| what | job | result |
|---|---|---|
| smoke 2B (shortest pick, 2 q) | 36468571 | CHECK pass; L40S, ≈ 2 min per stream |
| smoke 9B | 36468572 | CHECK pass; A100 80 GB, ≈ 4.5 min per stream |
| full 2B | 36500799 (0-1) | done; slot A 59.7% over 4 orders |
| full 9B | 36500800 (0-1) | done; slot A 17.9%; reads agree 98-99% |
Note: a 60-min video is 441,704 tokens, above the 262,144 the model was trained on (tokenizer warning). Recorded as a possible factor.

## 4. Resources
≈ 3 GPU-h in all (2B ≈ 1 h, 9B ≈ 2 h).

## 5. Deliverables
Report `reports/167_<date>_first_option_check.md` (an167.py table), ledger row (diagnostic), comment on #10 and this ticket's issue.
