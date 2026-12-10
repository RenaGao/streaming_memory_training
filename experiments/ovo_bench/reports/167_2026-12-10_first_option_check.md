# ovo-167 Why 2B picks the first option on long videos: model or read code? (T014, 2026-12-10)

## Setup
- Ticket T014 (#15); Bryan 2026-12-09: "please do"; independent review skipped (Bryan: "the smoke test is enough"). No training; diagnostic.
- 10 LVBench videos >= 60 min (evenly spaced length quantiles), all 137 questions, 4 cyclic option orders. Qwen3.5-2B and 9B, same code.
- Streams: Later-Use Memory (base), Random (same layout and size), question only. Reads: the 2B tables' read (qpass, bf16 letter
  scores), the same with float32 letters, and the older read (model's own attention path, same cache).
- Scripts `ovo_bench/m167.py`, `m167.slurm`, `an167.py`; outputs `results/r167/` (punim0478/bryan/smt_dev); table `results/r167/an167.txt`.
- Jobs: smoke 36468571 (2B), 36468572 (9B), both CHECK pass; full 2B 36500799 (0-1), 9B 36500800 (0-1), all COMPLETED. 4.74 GPU-h.

## Results (an167.py; share of answers in the first displayed slot over 4 orders, unbiased = 25%; truth in A at original order 28.5%)
| model | read | A, 4 orders | A, original | acc original | acc order-averaged | ties |
|---|---|---|---|---|---|---|
| 2B | question only | 8.2% | 10.2% | 21.2 | 21.9 | 4.4% |
| 2B | base, new read | 59.7% | 62.0% | 41.6 | 55.5 | 4.7% |
| 2B | base, float32 letters | 57.5% | 59.9% | 40.1 | 55.5 | 0.0% |
| 2B | base, older read | 59.3% | 61.3% | 40.9 | 54.7 | 5.1% |
| 2B | Random, new read | 46.4% | 46.0% | 38.0 | 44.5 | 7.8% |
| 2B | Random, older read | 46.7% | 46.0% | 37.2 | 43.8 | 8.4% |
| 9B | question only | 9.9% | 7.3% | 17.5 | 24.1 | 3.5% |
| 9B | base, new read | 17.9% | 21.2% | 44.5 | 53.3 | 2.6% |
| 9B | base, older read | 17.7% | 21.2% | 43.8 | 53.3 | 2.2% |
| 9B | Random, new read | 17.9% | 21.2% | 42.3 | 46.7 | 2.4% |

New and older read give the same answer on the same cache: 2B base 98.0%, Random 96.4%; 9B base 99.1%, Random 97.4%.
2B base, slot A by video length: 60-90 min 59.4% (77 q), 90-120 min 56.2% (44 q), 120+ min 70.3% (16 q). 9B: 16.2%, 19.9%, 20.3%.
Letter probability median 0.977 (2B) / 0.991 (9B); 9B Random's top token is not a letter on 12.4% of reads.

## Verdict
Diagnostic; outcome row 1 of the ticket (written before the run): 9B unbiased, 2B biased, and the reads agree on the same cache, so
it is a 2B model limit, not a read-code bug. T004 / T003 answers stand. Every 2B table reports order-averaged accuracy next to the
original order.

## Limits
- 10 videos, 137 questions, LVBench only; videos >= 60 min (441,704+ tokens, beyond the 262,144 the model was trained on).
- 2B with question only is not biased (8.2%); the bias appears with the video memory and is larger with the base memory than with Random.
