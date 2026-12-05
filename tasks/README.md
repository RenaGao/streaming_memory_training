# Tasks

**Roadmap (rendered page):** [raw.githack.com/RenaGao/streaming_memory…](https://raw.githack.com/RenaGao/streaming_memory_training/dev/docs/first_impression_roadmap.html) — the idea, rules, plan, results table and all tickets in one page.
Source: [`docs/first_impression_roadmap.html`](../docs/first_impression_roadmap.html); GitHub shows only the code, so open the rendered link.

Self-contained task descriptions that can be handed to another agent. Each task file states the goal, exact settings, data, commands,
resources, deliverables and the questions the user must decide first. Background: [`docs/HANDOFF.md`](../docs/HANDOFF.md); rules:
[`AGENTS.md`](../AGENTS.md). When you take a task, put your name under "owner", set status to `In progress by <name>`, and claim an experiment id in
`experiments/RUNNING.md`; when done, set status to `Done` and add the ledger id.

Status is one of: **In progress by <name>** · **Incomplete** (not started or waiting, with the reason) · **Deleted** (with the reason) ·
**Done** (with the ledger id). Priority: Must · High · Medium · Low · Hold (waits for a rule or a decision). Category = stage of the token
life cycle or another line of work, as in `experiments/direction_groups.csv`.

| id | title | status | priority | category (token life cycle) | stage | owner | file |
|---|---|---|---|---|---|---|---|
| T001 | Full LVBench (103 videos, 1,549 q): Qwen3.5-0.8B / 2B / 4B run, 9B from existing results — full KV vs B1-like bounded store | Done (ovo-115) | — | evaluation, controls and diagnosis | done (ovo-115) | Codex | [T001_lvbench_full_kv_vs_b1_four_sizes.md](T001_lvbench_full_kv_vs_b1_four_sizes.md) (data: `T001_data/`) |
| T002 | Stage-1 projector on all 378 Vript training streams (ovo-125 B2 recipe, both loss weights 1); GPU deadline 2026-11-18 | Done (ovo-135) | — | segment path | done (ovo-135; local artifacts verified) | Codex | [T002_vript_stage1_projector_full.md](T002_vript_stage1_projector_full.md) (code: `T002_code/`; data: Google Drive `streaming_memory_T002_vript_stage1/`) |
| T003 ([#5](https://github.com/RenaGao/streaming_memory_training/issues/5)) | Qwen3.5-9B main-table rows in one job (Later-Use Memory, Random, Recent, DeltaS + other-video read), full LVBench, ovo-161; DeltaS stream waits for T007 | In progress by Bryan (with Claude) | Must | evaluation, controls and diagnosis | approved 2026-12-04; scripts written, smoke not run | Bryan | [T003_9b_main_table_one_job.md](T003_9b_main_table_one_job.md) |
| T004 ([#4](https://github.com/RenaGao/streaming_memory_training/issues/4)) | Scoring-window sweep on Qwen3.5-2B (own chunk, doubling grid 1, 2, 4, 8, 16 s, ~10 = current, rescoring; + 2B other-video read), full LVBench, ovo-162; waits for T009/T012 so T009b streams join the same job | In progress by Bryan (with Claude) | Must | LC3 first-impression window | approved 2026-12-04; scripts written, smoke not run | Bryan | [T004_window_sweep_2b.md](T004_window_sweep_2b.md) |
| T005 ([#9](https://github.com/RenaGao/streaming_memory_training/issues/9)) | 9B window confirmation (base, own chunk, best window from T004 / T009b; stream list set from T004), full LVBench, ovo-163 | Incomplete (runs only if T004 / T009b give a winner other than the current window; else deleted) | High | LC3 first-impression window | approved 2026-12-04, waits for T004 | Bryan | [T005_window_confirm_9b.md](T005_window_confirm_9b.md) |
| T006 ([#11](https://github.com/RenaGao/streaming_memory_training/issues/11)) | Cost of scoring: seconds per chunk and peak GPU memory, Full KV vs Later-Use Memory vs DeltaS, 2B and 9B, 5 LVBench videos, ovo-164 | In progress by Bryan (with Claude) | High | evaluation, controls and diagnosis | approved 2026-12-04; script written, smoke not run | Bryan | [T006_scoring_cost.md](T006_scoring_cost.md) |
| T007 ([#6](https://github.com/RenaGao/streaming_memory_training/issues/6)) | Check our DeltaS implementation against the authors' public code; note of differences; rerun ticket only if one matters | Incomplete (not started) | Must | evaluation, controls and diagnosis | approved 2026-12-04; not started (no GPU) | Bryan | [T007_deltas_code_check.md](T007_deltas_code_check.md) |
| T008 ([#10](https://github.com/RenaGao/streaming_memory_training/issues/10)) | MLVU dev, multiple-choice questions on videos ≥ 20 min, 2B: Later-Use Memory vs Random vs DeltaS | Incomplete (step 1 not started) | High | evaluation, controls and diagnosis | approved 2026-12-04; data check first | Bryan | [T008_mlvu_long_2b.md](T008_mlvu_long_2b.md) |
| T009 ([#3](https://github.com/RenaGao/streaming_memory_training/issues/3)) | How attention to a token behaves in its first ~10 s (logging only, 2B, 20 LVBench videos): decides the rule for X before T009b | In progress by Bryan (with Claude): ovo-166 claimed 2026-12-05, smoke next | Must (run first) | LC3 first-impression window | approved 2026-12-05; scripts written, smoke next; ≈ 1 GPU-h | Bryan | [T009_attention_course_check.md](T009_attention_course_check.md) |
| T010 ([#7](https://github.com/RenaGao/streaming_memory_training/issues/7)) | Is the evidence still in memory at question time? Store logs saved by m161/m162/m163, CPU analysis `an_evkept.py` | In progress by Bryan (with Claude) | Must | LC6 question-time read | approved 2026-12-05; logging added, analysis tested on synthetic files; no GPU | Bryan | [T010_evidence_kept_at_question.md](T010_evidence_kept_at_question.md) |
| T011 ([#12](https://github.com/RenaGao/streaming_memory_training/issues/12)) | How much of the memory does a question use? Rena's coverage bound on the memory that survives to the question (capture in m162, `an_qatt.py`); step 2 method only if the rule says so | In progress by Bryan (with Claude) | Medium (step 2 Hold) | LC6 question-time read | step 1 approved 2026-12-05; capture added to T004, analysis tested on synthetic files; no extra GPU | Bryan | [T011_question_time_trick.md](T011_question_time_trick.md) |
| T012 ([#8](https://github.com/RenaGao/streaming_memory_training/issues/8)) | Exploratory: screen new X rules (own half-life, rank settles, per-head timescale, other content; plus fade) on the T009 log; up to 3 go to T009b | In progress by Bryan (with Claude) | High | LC3 first-impression window | approved 2026-12-05; in `an166.py` §6, tested on synthetic logs; no GPU | Bryan | [T012_x_candidates_screening.md](T012_x_candidates_screening.md) |
| T013 ([#13](https://github.com/RenaGao/streaming_memory_training/issues/13)) | Exploratory: does a small part of the video take over the store? Screen on T010 logs; rarity bonus only if the rule passes (LC4 blocked at level 1: needs level 2 or closing) | In progress by Bryan (with Claude) | Medium (step 2 Hold) | LC4 ranking at the cut-off | approved 2026-12-05; screen in `an_evkept.py`; no GPU | Bryan | [T013_rarity_bonus_screening.md](T013_rarity_bonus_screening.md) |

### Deleted (not run)
| id | idea | status | reason |
|---|---|---|---|
| D1 | Memory sizes (4K / 2K) for the window sweep | Deleted 2026-12-04/05 | memory size is not a claim of the paper; all main claims are at M = 8,192 |
| D2 | Separate 2B content-control ticket | Deleted 2026-12-04/05 | rides on T004 as the other-video read |
| D3 | 2B Random with a store in all layers (Table 1 caption) | Deleted 2026-12-04/05 | T003 runs 9B Random in the same layout as 2B, so Table 1 is consistent |
| D4 | SnapKV in our pipeline | Deleted 2026-12-04/05 | covered by the arrival-only and rescoring streams of T004 |
| D5 | Video-MME rerun without the memory set aside for segment entries | Deleted 2026-12-04/05 | the caveat works against Later-Use Memory, not for it |
| D6 | Object-tracking window; DeltaNet forget-gate window | Deleted 2026-12-04/05 | object matching too strict; forget gate fits one model |
| D7 | PR #1 subject / band-rerank bonuses (outside contributor) | Deleted 2026-12-04/05 | no reliable gain in their own table (every 95% CI includes 0); extra detector models |
