# T023 · Job 13 · Arrival plus subsequent attention on Qwen3.5-9B

Status Incomplete · Priority High · Category scoring · ovo-191 · [GPU handoff #20](https://github.com/RenaGao/streaming_memory_training/issues/20)

## 0. Question and interpretation

Does adding the arrival chunk improve LVBench accuracy over the original first-impression score? Arrival and later attention may be complementary. Expect a small gain if immediate salience helps with transient details. This exploratory ablation leaves the main method unchanged.

| Paired result against the original score | Interpretation and action |
|---|---|
| Interval above zero | Report a gain for this model and compare with Arrival to assess complementarity. |
| Interval includes zero | Report uncertainty and retain the current definition. |
| Interval below zero | Report the cost of including arrival under this scoring convention. |

Use Job 4's 8,192 average cache budget, 1,024-position suffix, layer layout, seeds and sampled, unmasked scoring attention. At each head and layer initialise the score with the own-chunk vote once, add subsequent votes through the exit chunk and freeze. No weights or tuning. This changes the retained stream, so replay the video. Earlier traces alone cannot supply the new accuracy.

Team analysis uses Job 4 base as primary comparator and Arrival as secondary. Match all 103 videos and 1,549 question IDs, seeds, labels, chunk counts and option orders before pairing. Report original-order accuracy differences with 10,000 paired video bootstrap draws (seed 27), four cyclic orders as sensitivity, and disclose separate jobs. The smoke checks implementation parity on a truncated stream. It does not establish exact reproducibility across full runs.

## GPU execution

Only Job 13 is released. Estimate 10–13 H20 GPU-hours total including the smoke. Pause and report if projected above 13. Use one visible GPU per process and allow 120 GB host RAM per process. Keep the Job 4 environment (Transformers 5.5.4), staged LVBench media, experiments/ovo_bench/data/lvb_full_stream.jsonl and experiments/ovo_bench/r47_seed_index.json. Keep identical absolute model path, data and shared output root across workers. Start at the clean revision linked in #20.

```bash
export SMT_ROOT="$PWD"
# Set MEMC_MODEL to the same absolute Qwen3.5-9B directory used in Job 4.
# Set ACL_OUTPUT to the shared output root.
: "${MEMC_MODEL:?}" "${ACL_OUTPUT:?}"
bash scripts/acl27/run.sh 13 smoke 0
```

Run smoke once. It checks the reference cache and logits, eviction, frozen scores and the inclusive sum before the streams diverge on 180 chunks from one video. Require exit 0, INCLUSIVE_CHECK, GPU_DONE and job13/passed.json. Only then distribute parts 0–31 inclusive once each, with P set to the part number.

```bash
bash scripts/acl27/run.sh 13 main "$P"
```

Main runs inclusive only. Each part must exit 0 and print GPU_DONE. Completed JSON/NPZ pairs resume at the same revision. Stop on failure and return logs and partial outputs. Return the full revision directory under ACL_OUTPUT including job13/smoke, job13/passed.json, job13/main (103 JSON with per-question logits for all four orders and 103 NPZ with kept IDs, spans and prefix), and logs. Include GPU type, elapsed GPU-hours, completed parts and errors. No scoring required.
